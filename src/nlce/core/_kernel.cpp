// Modular series engine: graded Rayleigh-Schroedinger over a finite state
// space, solved over a sequence of word-sized primes and lifted back to Q.
//
// Nothing here knows a Hamiltonian.  A caller supplies
//
//     a state space   L sites, local dimension d, optionally a conserved total
//     a diagonal      sum_k (rational coupling) * (integer-valued operator)
//     perturbations   V_0 .. V_{K-1}, the expansion being in g_0 .. g_{K-1}
//     a model space   m basis vectors, and the energy E_D they are degenerate at
//
// and gets back the block series h[i][j][key], where key runs over multi-indices
// of the g's.  m = 1, K = 1 is a non-degenerate ground-state energy series; m =
// L is a degenerate Bloch effective Hamiltonian; K > 1 is a multi-parameter
// expansion, whose g^1 and g^2 coefficients are the first and second
// derivatives of the energy, i.e. expectation values and susceptibilities.
//
// Operators are data, not code, because a callback per matrix element would
// give back everything the modular arithmetic wins.  Each term is
//
//     (support, table over the support configuration, parity mask)
//
// and the matrix element is table[config] times (-1)^(parity of the occupations
// under the mask).  That factorization is exact for any product of fermionic
// creation and annihilation operators -- the mask is the Jordan-Wigner string,
// derived by counting operators to the right of each site -- and the mask is
// zero for bosons and spins.  See tests/test_operators.py.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz.h>
#include <flint/fmpz_vec.h>
#include <flint/nmod.h>
#include <flint/ulong_extras.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define KER_OK 0
#define KER_DEGENERATE -3
#define KER_NOCONVERGE -4
#define KER_MEMORY -5
#define KER_OVERFLOW -6
#define KER_TRANSPOSE -7

#define KER_MAX_SUPPORT 4
#define KER_MAX_PARAMS 4

typedef uint64_t State;

static inline int64_t now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(
               steady_clock::now().time_since_epoch()).count();
}

static inline ulong mod_si(int64_t x, const nmod_t &mod) {
    ulong a = x < 0 ? ulong(-(x + 1)) + 1u : ulong(x);
    ulong r = n_mod2_preinv(a, mod.n, mod.ninv);
    return (x < 0 && r) ? mod.n - r : r;
}

// ---------------------------------------------------------------------------
// state space
// ---------------------------------------------------------------------------

// L digits in [0, d), packed `bits` to a site, optionally summing to N.  When N
// is fixed the states are bounded compositions and rank into a dense range,
// which is what lets a flat uint32 array replace a hash map; the per-site
// contribution to the rank is tabulated so that ranking costs L-1 lookups.
// d = 2 with N fixed gives the combinadic ranking of occupied-site subsets, so
// hard-core bosons, spins and fermions share this code with soft-core bosons.
struct Space {
    int L = 0, d = 2, bits = 1, N = -1;
    uint64_t nranks = 0;
    std::vector<uint64_t> off;         // [(site * (N+1) + left) * d + digit]
    std::vector<uint32_t> slot;
    static constexpr uint32_t NOSLOT = 0xffffffffu;

    inline int digit(State s, int i) const {
        return int((s >> (bits * i)) & ((State(1) << bits) - 1));
    }
    inline State put(State s, int i, int n) const {
        State m = ((State(1) << bits) - 1) << (bits * i);
        return (s & ~m) | (State(n) << (bits * i));
    }

    bool init(int L_, int d_, int N_) {
        L = L_;
        d = d_;
        N = N_;
        bits = 1;
        while ((1 << bits) < d) bits++;
        if (int64_t(bits) * L > 64) return false;

        if (N < 0) {                                   // unconstrained
            nranks = 1;
            for (int i = 0; i < L; i++) {
                if (nranks > (uint64_t(1) << 33) / uint64_t(d)) return false;
                nranks *= uint64_t(d);
            }
        } else {
            // cnt[m][S] = number of m-digit words in [0,d) summing to S
            size_t w = size_t(N) + 1;
            std::vector<uint64_t> cnt(w * (size_t(L) + 1), 0);
            cnt[0] = 1;                                 // m = 0, S = 0
            for (int m = 1; m <= L; m++)
                for (int S = 0; S <= N; S++) {
                    uint64_t a = 0;
                    for (int t = 0; t < d && t <= S; t++)
                        a += cnt[size_t(m - 1) * w + (S - t)];
                    cnt[size_t(m) * w + S] = a;
                }
            off.assign(size_t(L) * w * size_t(d), 0);
            for (int i = 0; i + 1 < L; i++) {
                int rest = L - i - 1;
                for (int S = 0; S <= N; S++) {
                    uint64_t a = 0;
                    // choosing digit n at site i leaves S-n bosons for the
                    // `rest` sites after it
                    for (int n = 0; n < d; n++) {
                        off[(size_t(i) * w + S) * d + n] = a;
                        if (n <= S) a += cnt[size_t(rest) * w + (S - n)];
                    }
                }
            }
            nranks = cnt[size_t(L) * w + N];
        }
        if (nranks > (uint64_t(1) << 33)) return false;
        slot.assign(size_t(nranks), NOSLOT);
        return true;
    }

    inline uint64_t rank(State s) const {
        if (N < 0) {
            uint64_t r = 0, pw = 1;
            for (int i = 0; i < L; i++) {
                r += uint64_t(digit(s, i)) * pw;
                pw *= uint64_t(d);
            }
            return r;
        }
        uint64_t r = 0;
        size_t w = size_t(N) + 1;
        int S = N;
        for (int i = 0; i + 1 < L; i++) {
            int n = digit(s, i);
            r += off[(size_t(i) * w + S) * d + n];
            S -= n;
        }
        return r;
    }
};

// ---------------------------------------------------------------------------
// operators
// ---------------------------------------------------------------------------

struct Term {
    int nsup = 0;
    int sup[KER_MAX_SUPPORT];
    uint64_t mask = 0;                 // sites whose occupation parity signs it
    std::vector<int32_t> out;          // packed destination config, -1 = kills
    std::vector<int32_t> coef;
};

struct Operator {
    std::vector<Term> terms;
};

static inline int local_config(const Space &sp, const Term &t, State s) {
    int idx = 0, pw = 1;
    for (int b = 0; b < t.nsup; b++) {
        idx += sp.digit(s, t.sup[b]) * pw;
        pw *= sp.d;
    }
    return idx;
}

static inline int mask_sign(const Space &sp, uint64_t mask, State s) {
    if (!mask) return 1;
    int par;
    if (sp.bits == 1) {
        par = __builtin_popcountll(s & mask) & 1;
    } else {
        int acc = 0;
        uint64_t m = mask;
        while (m) {
            int k = __builtin_ctzll(m);
            m &= m - 1;
            acc += sp.digit(s, k);
        }
        par = acc & 1;
    }
    return par ? -1 : 1;
}

// destination and coefficient of one term on one state; false when it kills it
static inline bool term_apply(const Space &sp, const Term &t, State s,
                              State *dst, int32_t *c) {
    int idx = local_config(sp, t, s);
    int32_t o = t.out[idx];
    if (o < 0) return false;
    *c = t.coef[idx] * mask_sign(sp, t.mask, s);
    if (!*c) return false;
    State ns = s;
    for (int b = 0; b < t.nsup; b++) {
        ns = sp.put(ns, t.sup[b], o % sp.d);
        o /= sp.d;
    }
    *dst = ns;
    return true;
}

// ---------------------------------------------------------------------------
// basis
// ---------------------------------------------------------------------------

struct Basis {
    std::vector<State> states;
    std::vector<uint32_t> layer_end;    // states within <= k applications
};

// BFS in layers from the model space, so that a vector of total degree D is
// supported on a prefix of the basis and every loop can stop at layer_end[D].
// A rank that is not injective merges distinct states, which shows up as a
// plausible but wrong series rather than as a crash, so the one comparison it
// costs on the insert path is worth paying.
static inline int intern(Space &sp, Basis &b, State s) {
    uint64_t r = sp.rank(s);
    uint32_t slot = sp.slot[r];
    if (slot == Space::NOSLOT) {
        if (b.states.size() >= Space::NOSLOT - 1) return KER_MEMORY;
        sp.slot[r] = uint32_t(b.states.size());
        b.states.push_back(s);
        return KER_OK;
    }
    return b.states[slot] == s ? KER_OK : KER_OVERFLOW;
}

static int build_basis(Space &sp, const std::vector<Operator> &pert,
                       const std::vector<State> &seeds, int depth, Basis &b) {
    for (State s : seeds) {
        int err = intern(sp, b, s);
        if (err != KER_OK) return err;
    }
    b.layer_end.push_back(uint32_t(b.states.size()));

    uint32_t lo = 0, hi = uint32_t(b.states.size());
    for (int k = 1; k <= depth; k++) {
        for (uint32_t idx = lo; idx < hi; idx++) {
            State st = b.states[idx];
            for (const Operator &op : pert)
                for (const Term &t : op.terms) {
                    State ns;
                    int32_t c;
                    if (!term_apply(sp, t, st, &ns, &c)) continue;
                    int err = intern(sp, b, ns);
                    if (err != KER_OK) return err;
                }
        }
        lo = hi;
        hi = uint32_t(b.states.size());
        b.layer_end.push_back(hi);
    }
    return KER_OK;
}

// ---------------------------------------------------------------------------
// hop graph
// ---------------------------------------------------------------------------

struct Csr {
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> dst;
    std::vector<int32_t> coef;
};

static uint64_t count_entries(const Space &sp, const Operator &op,
                              const Basis &b, uint32_t rows) {
    uint64_t n = 0;
    for (uint32_t i = 0; i < rows; i++) {
        State ns;
        int32_t c;
        for (const Term &t : op.terms)
            if (term_apply(sp, t, b.states[i], &ns, &c)) n++;
    }
    return n;
}

static void build_csr(const Space &sp, const Operator &op, const Basis &b,
                      uint32_t rows, Csr &h) {
    h.row_ptr.reserve(size_t(rows) + 1);
    h.row_ptr.push_back(0);
    for (uint32_t i = 0; i < rows; i++) {
        State ns;
        int32_t c;
        for (const Term &t : op.terms) {
            if (!term_apply(sp, t, b.states[i], &ns, &c)) continue;
            h.dst.push_back(sp.slot[sp.rank(ns)]);
            h.coef.push_back(c);
        }
        h.row_ptr.push_back(h.dst.size());
    }
}

// acc += op * psi, over rows [0, rows)
static void apply_op(const Space &sp, const Operator &op, const Csr *h,
                     const Basis &b, const ulong *psi, uint32_t rows,
                     ulong *acc, const nmod_t &mod) {
    if (h) {
        for (uint32_t i = 0; i < rows; i++) {
            ulong a = psi[i];
            if (!a) continue;
            for (uint64_t q = h->row_ptr[i]; q < h->row_ptr[i + 1]; q++) {
                ulong c = h->coef[q] < 0 ? nmod_neg(mod_si(-h->coef[q], mod), mod)
                                         : mod_si(h->coef[q], mod);
                acc[h->dst[q]] = nmod_add(acc[h->dst[q]], nmod_mul(a, c, mod), mod);
            }
        }
        return;
    }
    for (uint32_t i = 0; i < rows; i++) {
        ulong a = psi[i];
        if (!a) continue;
        State st = b.states[i];
        for (const Term &t : op.terms) {
            State ns;
            int32_t c;
            if (!term_apply(sp, t, st, &ns, &c)) continue;
            // an observable may leave the basis, where the vector it will be
            // contracted against is zero; a perturbation never does
            uint32_t dj = sp.slot[sp.rank(ns)];
            if (dj == Space::NOSLOT) continue;
            acc[dj] = nmod_add(acc[dj], nmod_mul(a, mod_si(c, mod), mod), mod);
        }
    }
}

// ---------------------------------------------------------------------------
// problem definition
// ---------------------------------------------------------------------------

struct Problem {
    Space sp;
    std::vector<Operator> pert;             // V_0 .. V_{K-1}
    std::vector<Operator> diag;             // integer-valued diagonal channels
    std::vector<int64_t> cnum, cden;        // couplings, one per channel
    int64_t ednum = 0, edden = 1;           // model-space energy E_D
    std::vector<State> pstates;             // model space
    std::vector<int32_t> psign;
    int order = 0, maxdeg = 0;
};

struct Options {
    int mode = 0, prime_bits = 61, max_primes = 1024;
    double csr_budget_gb = 4.0;
};

struct Report {
    int64_t primes = 0, bad = 0, states = 0, mode = 0, entries = 0;
    int64_t setup_us = 0, solve_us = 0, where = 0, keys = 0;
};

// multi-index bookkeeping: keys are exponent vectors of g_0..g_{K-1}, ordered
// by total degree then by the leading exponent, which is the order the
// recursion can be evaluated in
struct Keys {
    int K = 0;
    std::vector<std::vector<int>> key;
    std::vector<int> depth;
    std::vector<int> index;                 // packed exponent tuple -> key id
    std::vector<int> stride;
    int nkeys() const { return int(key.size()); }

    void build(int K_, int order, int maxdeg) {
        K = K_;
        std::vector<int> cur(K, 0);
        std::vector<std::vector<int>> all;
        // e_0 <= order, sum of the rest <= maxdeg
        std::vector<int> lim(K, maxdeg);
        lim[0] = order;
        std::vector<int> e(K, 0);
        while (true) {
            int rest = 0;
            for (int k = 1; k < K; k++) rest += e[k];
            if (rest <= maxdeg) all.push_back(e);
            int k = K - 1;
            while (k >= 0) {
                if (++e[k] <= lim[k]) break;
                e[k] = 0;
                k--;
            }
            if (k < 0) break;
        }
        std::stable_sort(all.begin(), all.end(),
                         [](const std::vector<int> &a, const std::vector<int> &b) {
                             int da = 0, db = 0;
                             for (int x : a) da += x;
                             for (int x : b) db += x;
                             if (da != db) return da < db;
                             return a[0] < b[0];
                         });
        key = all;
        stride.assign(K, 1);
        for (int k = K - 1; k >= 0; k--)
            stride[k] = (k == K - 1) ? 1 : stride[k + 1] * (lim[k + 1] + 1);
        int total = stride[0] * (lim[0] + 1);
        index.assign(size_t(total), -1);
        depth.resize(key.size());
        for (size_t i = 0; i < key.size(); i++) {
            int d = 0, off = 0;
            for (int k = 0; k < K; k++) {
                d += key[i][k];
                off += key[i][k] * stride[k];
            }
            depth[i] = d;
            index[size_t(off)] = int(i);
        }
    }

    int find(const std::vector<int> &e) const {
        int off = 0;
        for (int k = 0; k < K; k++) off += e[k] * stride[k];
        if (off < 0 || off >= int(index.size())) return -1;
        return index[size_t(off)];
    }
};

// ---------------------------------------------------------------------------
// one prime
// ---------------------------------------------------------------------------

// Returns false if p is a bad prime: it divides a coupling denominator, or a
// resolvent denominator that is nonzero over Q vanishes modulo p.  Neither is
// physical -- discard the prime and use another.
static bool solve_prime(const Problem &pr, const Basis &b,
                        const std::vector<Csr> &csr, bool use_csr,
                        const std::vector<std::vector<int32_t>> &dval,
                        const Keys &keys, ulong p, std::vector<ulong> &out) {
    const Space &sp = pr.sp;
    size_t N = b.states.size();
    int m = int(pr.pstates.size()), K = int(pr.pert.size()), nk = keys.nkeys();
    nmod_t mod;
    nmod_init(&mod, p);

    if (mod_si(pr.edden, mod) == 0) return false;
    ulong ed = nmod_mul(mod_si(pr.ednum, mod), n_invmod(mod_si(pr.edden, mod), p), mod);
    std::vector<ulong> cmod(pr.cnum.size());
    for (size_t k = 0; k < pr.cnum.size(); k++) {
        ulong den = mod_si(pr.cden[k], mod);
        if (den == 0) return false;
        cmod[k] = nmod_mul(mod_si(pr.cnum[k], mod), n_invmod(den, p), mod);
    }

    std::vector<char> inP(N, 0);
    for (State s : pr.pstates) inP[sp.slot[sp.rank(s)]] = 1;

    std::vector<ulong> rec(N, 0);
    for (size_t i = 0; i < N; i++) {
        if (inP[i]) continue;
        ulong e0 = 0;
        for (size_t k = 0; k < cmod.size(); k++)
            e0 = nmod_add(e0, nmod_mul(cmod[k], mod_si(dval[k][i], mod), mod), mod);
        ulong den = nmod_sub(ed, e0, mod);
        if (den == 0) return false;
        rec[i] = n_invmod(den, p);
    }

    // psi[j][key], each supported within depth(key) applications
    std::vector<std::vector<ulong>> psi(size_t(m) * nk);
    for (int j = 0; j < m; j++)
        for (int t = 0; t < nk; t++)
            psi[size_t(j) * nk + t].assign(b.layer_end[keys.depth[t]], 0);
    int zero = keys.find(std::vector<int>(K, 0));
    for (int j = 0; j < m; j++)
        psi[size_t(j) * nk + zero][sp.slot[sp.rank(pr.pstates[j])]] =
            pr.psign[j] > 0 ? 1 % p : nmod_neg(1 % p, mod);

    // h[i][j][key]
    std::vector<ulong> h(size_t(m) * m * nk, 0);
    std::vector<ulong> acc(N, 0);
    std::vector<int> lower(K);

    for (int t = 0; t < nk; t++) {
        if (t == zero) continue;
        const std::vector<int> &e = keys.key[t];
        uint32_t dstlim = b.layer_end[keys.depth[t]];
        for (int j = 0; j < m; j++) {
            std::fill(acc.begin(), acc.begin() + dstlim, 0);

            for (int a = 0; a < K; a++) {
                if (e[a] < 1) continue;
                lower = e;
                lower[a] -= 1;
                int s = keys.find(lower);
                if (s < 0) continue;
                uint32_t rows = b.layer_end[keys.depth[s]];
                apply_op(sp, pr.pert[a], use_csr ? &csr[a] : nullptr, b,
                         psi[size_t(j) * nk + s].data(), rows, acc.data(), mod);
            }

            for (int i = 0; i < m; i++) {
                ulong v = acc[sp.slot[sp.rank(pr.pstates[i])]];
                h[(size_t(i) * m + j) * nk + t] =
                    pr.psign[i] > 0 ? v : nmod_neg(v, mod);
            }

            for (int u = 0; u < nk; u++) {
                if (u == zero || u == t) continue;
                bool below = true;
                for (int k = 0; k < K && below; k++)
                    if (keys.key[u][k] > e[k]) below = false;
                if (!below) continue;
                for (int k = 0; k < K; k++) lower[k] = e[k] - keys.key[u][k];
                int s = keys.find(lower);
                if (s < 0) continue;
                uint32_t lim = b.layer_end[keys.depth[s]];
                for (int i = 0; i < m; i++) {
                    ulong c = h[(size_t(i) * m + j) * nk + u];
                    if (!c) continue;
                    const ulong *pv = psi[size_t(i) * nk + s].data();
                    for (uint32_t q = 0; q < lim; q++)
                        if (pv[q])
                            acc[q] = nmod_sub(acc[q], nmod_mul(c, pv[q], mod), mod);
                }
            }

            ulong *pk = psi[size_t(j) * nk + t].data();
            for (uint32_t q = 0; q < dstlim; q++)
                if (acc[q] && !inP[q]) pk[q] = nmod_mul(acc[q], rec[q], mod);
        }
    }

    // h[j][j][0] = E_D; every other zeroth-order block entry vanishes
    for (int j = 0; j < m; j++) h[(size_t(j) * m + j) * nk + zero] = ed;
    out.swap(h);
    return true;
}

// ---------------------------------------------------------------------------
// expectation values
// ---------------------------------------------------------------------------

// <A> = dE/dg by Hellmann-Feynman, evaluated as <phi|A|psi> / <phi|psi> with
// the left and right eigenvector series of the (non-symmetric) transformed
// Hamiltonian.  The multi-parameter recursion gets the same number as the g^1
// coefficient, but one operator at a time; a table of L^2 site pairs is far
// cheaper contracted against one stored pair of series than re-expanded per
// pair, which is why this path exists at all.

static void series_inv(const std::vector<ulong> &a, int order,
                       const nmod_t &mod, std::vector<ulong> &out) {
    out.assign(order + 1, 0);
    out[0] = n_invmod(a[0], mod.n);
    for (int n = 1; n <= order; n++) {
        ulong s = 0;
        for (int k = 1; k <= n; k++)
            if (a[k]) s = nmod_add(s, nmod_mul(a[k], out[n - k], mod), mod);
        out[n] = nmod_neg(nmod_mul(s, out[0], mod), mod);
    }
}

static void series_mul(const std::vector<ulong> &a, const std::vector<ulong> &b,
                       int order, const nmod_t &mod, std::vector<ulong> &out) {
    out.assign(order + 1, 0);
    for (int i = 0; i <= order; i++) {
        if (!a[i]) continue;
        for (int j = 0; j + i <= order; j++)
            if (b[j])
                out[i + j] = nmod_add(out[i + j], nmod_mul(a[i], b[j], mod), mod);
    }
}

// The non-degenerate recursion, keeping the vectors rather than only the block.
static void ground_recursion(const Space &sp, const Basis &b, const Operator &op,
                             const Csr *csr, const std::vector<ulong> &rec,
                             uint32_t ref_idx, int order, const nmod_t &mod,
                             std::vector<std::vector<ulong>> &psi,
                             std::vector<ulong> &E) {
    size_t N = b.states.size();
    psi.assign(size_t(order) + 1, std::vector<ulong>());
    for (int k = 0; k <= order; k++) psi[k].assign(b.layer_end[k], 0);
    psi[0][ref_idx] = 1 % mod.n;
    E.assign(size_t(order) + 1, 0);
    std::vector<ulong> acc(N, 0);

    for (int k = 1; k <= order; k++) {
        uint32_t src = b.layer_end[k - 1], dstlim = b.layer_end[k];
        std::fill(acc.begin(), acc.begin() + dstlim, 0);
        apply_op(sp, op, csr, b, psi[k - 1].data(), src, acc.data(), mod);
        E[k] = acc[ref_idx];
        for (int m = 1; m < k; m++) {
            if (!E[m]) continue;
            uint32_t lim = b.layer_end[k - m];
            const ulong *pm = psi[k - m].data();
            for (uint32_t i = 0; i < lim; i++)
                if (pm[i])
                    acc[i] = nmod_sub(acc[i], nmod_mul(E[m], pm[i], mod), mod);
        }
        ulong *pk = psi[k].data();
        for (uint32_t i = 0; i < dstlim; i++)
            if (acc[i] && i != ref_idx) pk[i] = nmod_mul(acc[i], rec[i], mod);
    }
}

struct ExpectProblem {
    Problem pr;                                  // model space holds the ref
    Operator pert_t;                             // the transposed perturbation
    std::vector<std::vector<Operator>> obs;      // each observable is a product
};

// One prime: both series, then every observable contracted against them.
// Returns false on a bad prime, and sets *mismatch if the left and right
// energies disagree, which means the supplied transpose is not one.
static bool solve_prime_expect(const ExpectProblem &ep, const Basis &b,
                               const std::vector<Csr> &csr, bool use_csr,
                               const std::vector<std::vector<int32_t>> &dval,
                               int order, ulong p, std::vector<ulong> &out,
                               bool *mismatch) {
    const Problem &pr = ep.pr;
    const Space &sp = pr.sp;
    size_t N = b.states.size();
    nmod_t mod;
    nmod_init(&mod, p);

    if (mod_si(pr.edden, mod) == 0) return false;
    ulong ed = nmod_mul(mod_si(pr.ednum, mod),
                        n_invmod(mod_si(pr.edden, mod), p), mod);
    std::vector<ulong> cmod(pr.cnum.size());
    for (size_t k = 0; k < pr.cnum.size(); k++) {
        ulong den = mod_si(pr.cden[k], mod);
        if (den == 0) return false;
        cmod[k] = nmod_mul(mod_si(pr.cnum[k], mod), n_invmod(den, p), mod);
    }
    uint32_t ref_idx = sp.slot[sp.rank(pr.pstates[0])];

    std::vector<ulong> rec(N, 0);
    for (size_t i = 0; i < N; i++) {
        if (i == ref_idx) continue;
        ulong e0 = 0;
        for (size_t k = 0; k < cmod.size(); k++)
            e0 = nmod_add(e0, nmod_mul(cmod[k], mod_si(dval[k][i], mod), mod), mod);
        ulong den = nmod_sub(ed, e0, mod);
        if (den == 0) return false;
        rec[i] = n_invmod(den, p);
    }

    std::vector<std::vector<ulong>> psi_r, psi_l;
    std::vector<ulong> Er, El;
    ground_recursion(sp, b, pr.pert[0], use_csr ? &csr[0] : nullptr, rec,
                     ref_idx, order, mod, psi_r, Er);
    ground_recursion(sp, b, ep.pert_t, use_csr ? &csr[1] : nullptr, rec,
                     ref_idx, order, mod, psi_l, El);
    if (Er != El) {
        *mismatch = true;
        return false;
    }

    int nobs = int(ep.obs.size());
    std::vector<ulong> norm(size_t(order) + 1, 0);
    std::vector<std::vector<ulong>> num(size_t(nobs),
                                        std::vector<ulong>(size_t(order) + 1, 0));
    std::vector<ulong> scratch, scratch2;

    for (int bb = 0; bb <= order; bb++) {
        const ulong *pb = psi_r[bb].data();
        uint32_t lim = b.layer_end[bb];

        for (uint32_t s = 0; s < lim; s++) {
            ulong x = pb[s];
            if (!x) continue;
            for (int a = 0; a + bb <= order; a++) {
                // psi_l[a] reaches layer_end[a], which grows with a, so a state
                // outside one order's support may well be inside a later one's
                if (s >= b.layer_end[a]) continue;
                ulong y = psi_l[a][s];
                if (y) norm[a + bb] = nmod_add(norm[a + bb],
                                               nmod_mul(x, y, mod), mod);
            }
        }

        for (int o = 0; o < nobs; o++) {
            const std::vector<Operator> &chain = ep.obs[size_t(o)];
            if (chain.size() == 1) {
                // fused: the operator is sparse, so walk it per state and index
                // straight into the left vectors rather than materialising A|psi>
                for (uint32_t s = 0; s < lim; s++) {
                    ulong x = pb[s];
                    if (!x) continue;
                    State st = b.states[s];
                    for (const Term &t : chain[0].terms) {
                        State ns;
                        int32_t c;
                        if (!term_apply(sp, t, st, &ns, &c)) continue;
                        uint32_t d = sp.slot[sp.rank(ns)];
                        if (d == Space::NOSLOT) continue;
                        ulong xc = nmod_mul(x, mod_si(c, mod), mod);
                        for (int a = 0; a + bb <= order; a++) {
                            if (d >= b.layer_end[a]) continue;
                            ulong y = psi_l[a][d];
                            if (y)
                                num[o][a + bb] = nmod_add(
                                    num[o][a + bb], nmod_mul(xc, y, mod), mod);
                        }
                    }
                }
            } else {
                // a product of operators needs the intermediate vector
                scratch.assign(N, 0);
                for (uint32_t s = 0; s < lim; s++)
                    scratch[s] = pb[s];
                uint32_t reach = lim;
                for (size_t q = chain.size(); q-- > 0;) {
                    scratch2.assign(N, 0);
                    apply_op(sp, chain[q], nullptr, b, scratch.data(), reach,
                             scratch2.data(), mod);
                    scratch.swap(scratch2);
                    reach = uint32_t(N);
                }
                for (int a = 0; a + bb <= order; a++) {
                    uint32_t alim = b.layer_end[a];
                    ulong acc = 0;
                    const ulong *pl = psi_l[a].data();
                    for (uint32_t s = 0; s < alim; s++)
                        if (pl[s] && scratch[s])
                            acc = nmod_add(acc, nmod_mul(pl[s], scratch[s], mod),
                                           mod);
                    num[o][a + bb] = nmod_add(num[o][a + bb], acc, mod);
                }
            }
        }
    }

    std::vector<ulong> inv;
    series_inv(norm, order, mod, inv);

    out.clear();
    out.insert(out.end(), Er.begin(), Er.end());
    std::vector<ulong> val;
    for (int o = 0; o < nobs; o++) {
        series_mul(num[size_t(o)], inv, order, mod, val);
        out.insert(out.end(), val.begin(), val.end());
    }
    return true;
}

// ---------------------------------------------------------------------------
// the multimodular run
// ---------------------------------------------------------------------------

struct Setup {
    Basis b;
    std::vector<std::vector<int32_t>> dval;
    std::vector<Csr> csr;
    bool use_csr = false;
};

// Basis, diagonal channels, the exact degeneracy test and the hop graphs:
// everything that depends on the cluster but not on the prime.
static int prepare(const Problem &pr, const Options &opt, int maxdepth,
                   Setup &su, Report &rep) {
    int64_t t0 = now_us();
    Space &sp = const_cast<Problem &>(pr).sp;
    Basis &b = su.b;
    int err = build_basis(sp, pr.pert, pr.pstates, maxdepth, b);
    if (err != KER_OK) return err;
    size_t N = b.states.size();

    std::vector<std::vector<int32_t>> &dval = su.dval;
    dval.resize(pr.diag.size());
    for (size_t k = 0; k < pr.diag.size(); k++) {
        dval[k].assign(N, 0);
        for (size_t i = 0; i < N; i++) {
            int64_t acc = 0;
            State ns;
            int32_t c;
            for (const Term &t : pr.diag[k].terms)
                if (term_apply(sp, t, b.states[i], &ns, &c)) acc += c;
            if (acc > INT32_MAX || acc < INT32_MIN) return KER_OVERFLOW;
            dval[k][i] = int32_t(acc);
        }
    }

    // A denominator that vanishes over Q is a degeneracy and must stop the run;
    // one that vanishes only modulo p is a bad prime and must not.  The two are
    // told apart here, once, in exact integer arithmetic over a common
    // denominator.
    int64_t B = pr.edden;
    for (size_t k = 0; k < pr.cden.size(); k++) {
        int64_t g = int64_t(n_gcd(ulong(std::abs(B)), ulong(std::abs(pr.cden[k]))));
        if (B > (int64_t(1) << 40) / (pr.cden[k] / g)) return KER_OVERFLOW;
        B = B / g * pr.cden[k];
    }
    std::vector<char> inP(N, 0);
    for (State s : pr.pstates) inP[sp.slot[sp.rank(s)]] = 1;
    for (size_t i = 0; i < N; i++) {
        if (inP[i]) continue;
        int64_t num = pr.ednum * (B / pr.edden);
        for (size_t k = 0; k < dval.size(); k++)
            num -= pr.cnum[k] * (B / pr.cden[k]) * int64_t(dval[k][i]);
        if (num == 0) {
            rep.where = int64_t(i);
            return KER_DEGENERATE;
        }
    }

    uint32_t rows = maxdepth >= 1 ? b.layer_end[maxdepth - 1] : 0;
    uint64_t entries = 0;
    for (const Operator &op : pr.pert) entries += count_entries(sp, op, b, rows);
    double gb = (double(entries) * 12 + double(rows) * 8 * pr.pert.size()) / 1e9;
    su.use_csr = (opt.mode == 1) || (opt.mode == 0 && gb <= opt.csr_budget_gb);

    su.csr.resize(pr.pert.size());
    if (su.use_csr)
        for (size_t a = 0; a < pr.pert.size(); a++)
            build_csr(sp, pr.pert[a], b, rows, su.csr[a]);

    rep.setup_us = now_us() - t0;
    rep.states = int64_t(N);
    rep.mode = su.use_csr ? 1 : 2;
    rep.entries = su.use_csr ? int64_t(entries) : 0;
    return KER_OK;
}

// Accumulate residues prime by prime until two moduli reconstruct the same
// values, which is the termination test; `step` fills one prime's residues.
template <class Step>
static int lift(int nout, const Options &opt, Step step,
                std::vector<std::string> &out, Report &rep) {
    fmpz *resid = _fmpz_vec_init(nout);
    fmpz_t M;
    fmpz_init(M);
    fmpq *prev = _fmpq_vec_init(nout);
    fmpq *cur = _fmpq_vec_init(nout);

    int used = 0, bad = 0, rc = KER_OK;
    bool have_prev = false, done = false;
    ulong p = UWORD(1) << (opt.prime_bits - 1);
    for (int tries = 0; tries < opt.max_primes && !done && rc == KER_OK; tries++) {
        p = n_nextprime(p, 1);
        std::vector<ulong> h;
        int st = step(p, h);
        if (st == 1) { bad++; continue; }
        if (st < 0) { rc = st; break; }
        // Residues stay in [0, M): fmpq_reconstruct_fmpz reads its input that
        // way and returns a wrong rational -- while reporting success -- given
        // the symmetric representative.  fmpz_CRT_ui also wants both moduli
        // above 1, so the first prime seeds the residues directly.
        if (used == 0) {
            for (int k = 0; k < nout; k++) fmpz_set_ui(resid + k, h[size_t(k)]);
            fmpz_set_ui(M, p);
        } else {
            for (int k = 0; k < nout; k++)
                fmpz_CRT_ui(resid + k, resid + k, M, h[size_t(k)], p, 0);
            fmpz_mul_ui(M, M, p);
        }
        used++;

        // One successful reconstruction means nothing: it succeeds from the
        // first prime on whatever the residue happens to be.
        bool ok = true;
        for (int k = 0; k < nout; k++)
            if (!fmpq_reconstruct_fmpz(cur + k, resid + k, M)) ok = false;
        if (ok && have_prev) {
            done = true;
            for (int k = 0; k < nout; k++)
                if (!fmpq_equal(cur + k, prev + k)) { done = false; break; }
        }
        if (ok && !done) {
            for (int k = 0; k < nout; k++) fmpq_set(prev + k, cur + k);
            have_prev = true;
        }
    }

    if (rc == KER_OK && done) {
        out.clear();
        out.reserve(size_t(nout));
        for (int k = 0; k < nout; k++) {
            char *s = fmpq_get_str(nullptr, 10, cur + k);
            out.push_back(s);
            flint_free(s);
        }
    } else if (rc == KER_OK) {
        rc = KER_NOCONVERGE;
    }
    rep.primes = used;
    rep.bad = bad;

    _fmpq_vec_clear(prev, nout);
    _fmpq_vec_clear(cur, nout);
    _fmpz_vec_clear(resid, nout);
    fmpz_clear(M);
    return rc;
}

static int run_expect(const ExpectProblem &ep, const Options &opt, int order,
                      std::vector<std::string> &out, Report &rep) {
    Setup su;
    int err = prepare(ep.pr, opt, order, su, rep);
    if (err != KER_OK) return err;
    rep.keys = int64_t(ep.obs.size()) + 1;

    int64_t t1 = now_us();
    bool mismatch = false;
    int nout = (order + 1) * (1 + int(ep.obs.size()));
    int rc = lift(nout, opt, [&](ulong p, std::vector<ulong> &h) {
        if (solve_prime_expect(ep, su.b, su.csr, su.use_csr, su.dval, order, p,
                               h, &mismatch))
            return 0;
        return mismatch ? int(KER_TRANSPOSE) : 1;
    }, out, rep);
    rep.solve_us = now_us() - t1;
    return rc;
}

static int run(const Problem &pr, const Options &opt, const Keys &keys,
               std::vector<std::string> &out, Report &rep) {
    int maxdepth = 0;
    for (int d : keys.depth) maxdepth = std::max(maxdepth, d);
    Setup su;
    int err = prepare(pr, opt, maxdepth, su, rep);
    if (err != KER_OK) return err;
    rep.keys = keys.nkeys();

    int64_t t1 = now_us();
    int m = int(pr.pstates.size());
    int nout = m * m * keys.nkeys();
    int rc = lift(nout, opt, [&](ulong p, std::vector<ulong> &h) {
        return solve_prime(pr, su.b, su.csr, su.use_csr, su.dval, keys, p, h)
                   ? 0 : 1;
    }, out, rep);
    rep.solve_us = now_us() - t1;
    return rc;
}

// ---------------------------------------------------------------------------
// Python glue
// ---------------------------------------------------------------------------

static int parse_term(PyObject *obj, const Space &sp, Term &t) {
    PyObject *sup, *out, *coef;
    unsigned long long mask;
    if (!PyArg_ParseTuple(obj, "OKOO", &sup, &mask, &out, &coef)) return -1;
    t.mask = uint64_t(mask);

    PyObject *ss = PySequence_Fast(sup, "support must be a sequence");
    if (!ss) return -1;
    t.nsup = int(PySequence_Fast_GET_SIZE(ss));
    if (t.nsup < 1 || t.nsup > KER_MAX_SUPPORT) {
        Py_DECREF(ss);
        PyErr_Format(PyExc_ValueError, "support size must be 1..%d",
                     KER_MAX_SUPPORT);
        return -1;
    }
    int want = 1;
    for (int b = 0; b < t.nsup; b++) {
        long s = PyLong_AsLong(PySequence_Fast_GET_ITEM(ss, b));
        if (s < 0 || s >= sp.L) {
            Py_DECREF(ss);
            PyErr_Format(PyExc_ValueError, "support site %ld out of range", s);
            return -1;
        }
        t.sup[b] = int(s);
        want *= sp.d;
    }
    Py_DECREF(ss);

    PyObject *os = PySequence_Fast(out, "out must be a sequence");
    PyObject *cs = os ? PySequence_Fast(coef, "coef must be a sequence") : nullptr;
    if (!os || !cs) {
        Py_XDECREF(os);
        Py_XDECREF(cs);
        return -1;
    }
    if (PySequence_Fast_GET_SIZE(os) != want ||
        PySequence_Fast_GET_SIZE(cs) != want) {
        Py_DECREF(os);
        Py_DECREF(cs);
        PyErr_Format(PyExc_ValueError,
                     "term tables must have d^|support| = %d entries", want);
        return -1;
    }
    t.out.resize(want);
    t.coef.resize(want);
    for (int i = 0; i < want; i++) {
        long o = PyLong_AsLong(PySequence_Fast_GET_ITEM(os, i));
        long c = PyLong_AsLong(PySequence_Fast_GET_ITEM(cs, i));
        if (PyErr_Occurred()) { Py_DECREF(os); Py_DECREF(cs); return -1; }
        if (o >= want) {
            Py_DECREF(os);
            Py_DECREF(cs);
            PyErr_Format(PyExc_ValueError, "out entry %ld out of range", o);
            return -1;
        }
        t.out[i] = int32_t(o);
        t.coef[i] = int32_t(c);
    }
    Py_DECREF(os);
    Py_DECREF(cs);

    // A term that changes the conserved total leaves the state space, and its
    // destination would be ranked against the wrong table -- silently, since
    // the rank of a state with the wrong total is still a number.
    if (sp.N >= 0) {
        for (int i = 0; i < want; i++) {
            if (t.out[i] < 0) continue;
            int a = 0, bsum = 0, x = i, y = t.out[i];
            for (int q = 0; q < t.nsup; q++) {
                a += x % sp.d;
                bsum += y % sp.d;
                x /= sp.d;
                y /= sp.d;
            }
            if (a != bsum) {
                PyErr_Format(PyExc_ValueError,
                             "term does not conserve the total: configuration "
                             "%d sums to %d and its image to %d", i, a, bsum);
                return -1;
            }
        }
    }
    return 0;
}

static int parse_operator(PyObject *obj, const Space &sp, Operator &op) {
    PyObject *seq = PySequence_Fast(obj, "operator must be a sequence of terms");
    if (!seq) return -1;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    op.terms.resize(size_t(n));
    for (Py_ssize_t i = 0; i < n; i++)
        if (parse_term(PySequence_Fast_GET_ITEM(seq, i), sp, op.terms[size_t(i)])) {
            Py_DECREF(seq);
            return -1;
        }
    Py_DECREF(seq);
    return 0;
}

static int parse_state(PyObject *obj, const Space &sp, State *s) {
    PyObject *seq = PySequence_Fast(obj, "state must be a sequence");
    if (!seq) return -1;
    if (PySequence_Fast_GET_SIZE(seq) != sp.L) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "state has the wrong length");
        return -1;
    }
    State v = 0;
    int total = 0;
    for (int i = 0; i < sp.L; i++) {
        long n = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
        if (n < 0 || n >= sp.d) {
            Py_DECREF(seq);
            PyErr_Format(PyExc_ValueError, "occupation %ld outside [0, d)", n);
            return -1;
        }
        v = sp.put(v, i, int(n));
        total += int(n);
    }
    Py_DECREF(seq);
    if (sp.N >= 0 && total != sp.N) {
        PyErr_Format(PyExc_ValueError,
                     "state sums to %d, not the conserved total %d", total, sp.N);
        return -1;
    }
    *s = v;
    return 0;
}

static int parse_rational(PyObject *obj, int64_t *num, int64_t *den) {
    long long a, b;
    if (!PyArg_ParseTuple(obj, "LL", &a, &b)) return -1;
    if (b == 0) {
        PyErr_SetString(PyExc_ValueError, "zero denominator");
        return -1;
    }
    if (b < 0) { a = -a; b = -b; }
    *num = a;
    *den = b;
    return 0;
}

// the diagonal: one integer-valued operator per rational coupling
static int parse_channels(PyObject *diag_obj, PyObject *coup_obj, Problem &pr) {
    PyObject *seq = PySequence_Fast(diag_obj, "diagonal must be a sequence");
    if (!seq) return -1;
    Py_ssize_t nd = PySequence_Fast_GET_SIZE(seq);
    pr.diag.resize(size_t(nd));
    for (Py_ssize_t k = 0; k < nd; k++)
        if (parse_operator(PySequence_Fast_GET_ITEM(seq, k), pr.sp,
                           pr.diag[size_t(k)])) {
            Py_DECREF(seq);
            return -1;
        }
    Py_DECREF(seq);

    seq = PySequence_Fast(coup_obj, "couplings must be a sequence");
    if (!seq) return -1;
    if (PySequence_Fast_GET_SIZE(seq) != nd) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "one coupling per diagonal channel");
        return -1;
    }
    for (Py_ssize_t k = 0; k < nd; k++) {
        int64_t a, b;
        if (parse_rational(PySequence_Fast_GET_ITEM(seq, k), &a, &b)) {
            Py_DECREF(seq);
            return -1;
        }
        pr.cnum.push_back(a);
        pr.cden.push_back(b);
    }
    Py_DECREF(seq);
    return 0;
}

PyDoc_STRVAR(solve_doc,
"solve(L, d, n, perturbations, diagonal, couplings, ed, model_space, order,\n"
"      maxdeg, mode, prime_bits, max_primes, csr_budget_gb) -> (blocks, report)\n"
"\n"
"Graded Rayleigh-Schroedinger series, solved multimodularly.  Wrapped by\n"
"nlce.core.kernel, which is the intended caller and documents the arguments.");

static PyObject *py_solve(PyObject *self, PyObject *args) {
    int L, d, n, order, maxdeg;
    PyObject *pert_obj, *diag_obj, *coup_obj, *ed_obj, *ms_obj;
    Options opt;
    if (!PyArg_ParseTuple(args, "iiiOOOOOiiiiid", &L, &d, &n, &pert_obj,
                          &diag_obj, &coup_obj, &ed_obj, &ms_obj, &order,
                          &maxdeg, &opt.mode, &opt.prime_bits, &opt.max_primes,
                          &opt.csr_budget_gb))
        return nullptr;

    Problem pr;
    if (L < 1 || d < 2)
        return PyErr_Format(PyExc_ValueError, "need L >= 1 and d >= 2");
    if (order < 0 || maxdeg < 0)
        return PyErr_Format(PyExc_ValueError, "order and maxdeg must be >= 0");
    if (opt.prime_bits < 3 || opt.prime_bits > 62)
        return PyErr_Format(PyExc_ValueError, "prime_bits must be in [3, 62]");
    if (opt.max_primes < 1)
        return PyErr_Format(PyExc_ValueError, "max_primes must be positive");
    if (opt.mode < 0 || opt.mode > 2)
        return PyErr_Format(PyExc_ValueError, "mode must be 0, 1 or 2");
    if (!pr.sp.init(L, d, n))
        return PyErr_Format(PyExc_ValueError,
                            "state space too large to index: L=%d d=%d n=%d",
                            L, d, n);

    PyObject *seq = PySequence_Fast(pert_obj, "perturbations must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t K = PySequence_Fast_GET_SIZE(seq);
    if (K < 1 || K > KER_MAX_PARAMS) {
        Py_DECREF(seq);
        return PyErr_Format(PyExc_ValueError, "need 1..%d perturbations",
                            KER_MAX_PARAMS);
    }
    pr.pert.resize(size_t(K));
    for (Py_ssize_t a = 0; a < K; a++)
        if (parse_operator(PySequence_Fast_GET_ITEM(seq, a), pr.sp,
                           pr.pert[size_t(a)])) {
            Py_DECREF(seq);
            return nullptr;
        }
    Py_DECREF(seq);

    if (parse_channels(diag_obj, coup_obj, pr)) return nullptr;
    if (parse_rational(ed_obj, &pr.ednum, &pr.edden)) return nullptr;

    seq = PySequence_Fast(ms_obj, "model_space must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t m = PySequence_Fast_GET_SIZE(seq);
    if (m < 1) {
        Py_DECREF(seq);
        return PyErr_Format(PyExc_ValueError, "model space must be non-empty");
    }
    for (Py_ssize_t j = 0; j < m; j++) {
        PyObject *st;
        int sign;
        if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq, j), "Oi", &st, &sign)) {
            Py_DECREF(seq);
            return nullptr;
        }
        State s;
        if (parse_state(st, pr.sp, &s)) { Py_DECREF(seq); return nullptr; }
        pr.pstates.push_back(s);
        pr.psign.push_back(sign < 0 ? -1 : 1);
    }
    Py_DECREF(seq);

    Keys keys;
    keys.build(int(K), order, maxdeg);

    std::vector<std::string> flat;
    Report rep;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = run(pr, opt, keys, flat, rep);
    Py_END_ALLOW_THREADS

    switch (rc) {
    case KER_OK:
        break;
    case KER_DEGENERATE:
        return PyErr_Format(PyExc_ZeroDivisionError,
                            "degenerate resolvent denominator at basis state %lld",
                            (long long)rep.where);
    case KER_NOCONVERGE:
        return PyErr_Format(PyExc_RuntimeError,
                            "rational reconstruction did not converge in %d "
                            "primes (%lld rejected)", opt.max_primes,
                            (long long)rep.bad);
    case KER_OVERFLOW:
        return PyErr_Format(PyExc_RuntimeError,
                            "integer overflow in the diagonal channels");
    default:
        return PyErr_NoMemory();
    }

    // blocks: {key tuple: [[coefficient string] * m] * m}
    PyObject *blocks = PyDict_New();
    if (!blocks) return nullptr;
    int nk = keys.nkeys();
    for (int t = 0; t < nk; t++) {
        PyObject *ktup = PyTuple_New(K);
        if (!ktup) { Py_DECREF(blocks); return nullptr; }
        for (Py_ssize_t k = 0; k < K; k++)
            PyTuple_SET_ITEM(ktup, k, PyLong_FromLong(keys.key[t][k]));
        PyObject *rows = PyList_New(m);
        for (Py_ssize_t i = 0; i < m; i++) {
            PyObject *row = PyList_New(m);
            for (Py_ssize_t j = 0; j < m; j++)
                PyList_SET_ITEM(row, j, PyUnicode_FromString(
                    flat[(size_t(i) * m + j) * nk + t].c_str()));
            PyList_SET_ITEM(rows, i, row);
        }
        if (PyDict_SetItem(blocks, ktup, rows) < 0) {
            Py_DECREF(ktup);
            Py_DECREF(rows);
            Py_DECREF(blocks);
            return nullptr;
        }
        Py_DECREF(ktup);
        Py_DECREF(rows);
    }

    PyObject *info = Py_BuildValue(
        "{s:L,s:L,s:L,s:s,s:L,s:L,s:d,s:d}",
        "primes", (long long)rep.primes,
        "bad_primes", (long long)rep.bad,
        "states", (long long)rep.states,
        "hops", rep.mode == 1 ? "csr" : "matrix-free",
        "hop_entries", (long long)rep.entries,
        "keys", (long long)rep.keys,
        "setup", double(rep.setup_us) / 1e6,
        "solve", double(rep.solve_us) / 1e6);
    if (!info) { Py_DECREF(blocks); return nullptr; }
    return Py_BuildValue("(NN)", blocks, info);
}

PyDoc_STRVAR(expectations_doc,
"expectations(L, d, n, pert, pert_t, diagonal, couplings, ed, ref, observables,\n"
"             order, mode, prime_bits, max_primes, csr_budget_gb)\n"
"        -> (energy, values, report)\n"
"\n"
"Ground-state expectation values <A> = <phi|A|psi>/<phi|psi>, contracted from\n"
"the left and right eigenvector series.  `pert_t` is the transpose of `pert`\n"
"and each observable is a sequence of operators applied right to left.\n"
"Wrapped by nlce.core.kernel.");

static PyObject *py_expectations(PyObject *self, PyObject *args) {
    int L, d, n, order;
    PyObject *pert_obj, *pert_t_obj, *diag_obj, *coup_obj, *ed_obj, *ref_obj,
        *obs_obj;
    Options opt;
    if (!PyArg_ParseTuple(args, "iiiOOOOOOOiiiid", &L, &d, &n, &pert_obj,
                          &pert_t_obj, &diag_obj, &coup_obj, &ed_obj, &ref_obj,
                          &obs_obj, &order, &opt.mode, &opt.prime_bits,
                          &opt.max_primes, &opt.csr_budget_gb))
        return nullptr;

    if (L < 1 || d < 2)
        return PyErr_Format(PyExc_ValueError, "need L >= 1 and d >= 2");
    if (order < 0) return PyErr_Format(PyExc_ValueError, "order must be >= 0");
    if (opt.prime_bits < 3 || opt.prime_bits > 62)
        return PyErr_Format(PyExc_ValueError, "prime_bits must be in [3, 62]");
    if (opt.max_primes < 1)
        return PyErr_Format(PyExc_ValueError, "max_primes must be positive");
    if (opt.mode < 0 || opt.mode > 2)
        return PyErr_Format(PyExc_ValueError, "mode must be 0, 1 or 2");

    ExpectProblem ep;
    Problem &pr = ep.pr;
    if (!pr.sp.init(L, d, n))
        return PyErr_Format(PyExc_ValueError,
                            "state space too large to index: L=%d d=%d n=%d",
                            L, d, n);

    pr.pert.resize(2);
    if (parse_operator(pert_obj, pr.sp, pr.pert[0])) return nullptr;
    if (parse_operator(pert_t_obj, pr.sp, pr.pert[1])) return nullptr;
    ep.pert_t = pr.pert[1];

    if (parse_channels(diag_obj, coup_obj, pr)) return nullptr;
    if (parse_rational(ed_obj, &pr.ednum, &pr.edden)) return nullptr;

    State ref;
    if (parse_state(ref_obj, pr.sp, &ref)) return nullptr;
    pr.pstates.push_back(ref);
    pr.psign.push_back(1);

    PyObject *seq = PySequence_Fast(obs_obj, "observables must be a sequence");
    if (!seq) return nullptr;
    Py_ssize_t nobs = PySequence_Fast_GET_SIZE(seq);
    ep.obs.resize(size_t(nobs));
    for (Py_ssize_t o = 0; o < nobs; o++) {
        PyObject *chain = PySequence_Fast(PySequence_Fast_GET_ITEM(seq, o),
                                          "an observable is a sequence of "
                                          "operators");
        if (!chain) { Py_DECREF(seq); return nullptr; }
        Py_ssize_t nc = PySequence_Fast_GET_SIZE(chain);
        if (nc < 1) {
            Py_DECREF(chain);
            Py_DECREF(seq);
            return PyErr_Format(PyExc_ValueError, "empty observable");
        }
        ep.obs[size_t(o)].resize(size_t(nc));
        for (Py_ssize_t q = 0; q < nc; q++)
            if (parse_operator(PySequence_Fast_GET_ITEM(chain, q), pr.sp,
                               ep.obs[size_t(o)][size_t(q)])) {
                Py_DECREF(chain);
                Py_DECREF(seq);
                return nullptr;
            }
        Py_DECREF(chain);
    }
    Py_DECREF(seq);

    std::vector<std::string> flat;
    Report rep;
    int rc;
    Py_BEGIN_ALLOW_THREADS
    rc = run_expect(ep, opt, order, flat, rep);
    Py_END_ALLOW_THREADS

    switch (rc) {
    case KER_OK:
        break;
    case KER_DEGENERATE:
        return PyErr_Format(PyExc_ZeroDivisionError,
                            "degenerate resolvent denominator at basis state %lld",
                            (long long)rep.where);
    case KER_NOCONVERGE:
        return PyErr_Format(PyExc_RuntimeError,
                            "rational reconstruction did not converge in %d "
                            "primes (%lld rejected)", opt.max_primes,
                            (long long)rep.bad);
    case KER_TRANSPOSE:
        return PyErr_Format(PyExc_ValueError,
                            "the left and right energy series differ, so the "
                            "operator given as the transpose is not one");
    case KER_OVERFLOW:
        return PyErr_Format(PyExc_RuntimeError,
                            "integer overflow in the diagonal channels");
    default:
        return PyErr_NoMemory();
    }

    PyObject *energy = PyList_New(order + 1);
    for (int k = 0; k <= order; k++)
        PyList_SET_ITEM(energy, k, PyUnicode_FromString(flat[size_t(k)].c_str()));
    PyObject *values = PyList_New(nobs);
    for (Py_ssize_t o = 0; o < nobs; o++) {
        PyObject *row = PyList_New(order + 1);
        for (int k = 0; k <= order; k++)
            PyList_SET_ITEM(row, k, PyUnicode_FromString(
                flat[size_t((o + 1) * (order + 1) + k)].c_str()));
        PyList_SET_ITEM(values, o, row);
    }
    PyObject *info = Py_BuildValue(
        "{s:L,s:L,s:L,s:s,s:L,s:L,s:d,s:d}",
        "primes", (long long)rep.primes,
        "bad_primes", (long long)rep.bad,
        "states", (long long)rep.states,
        "hops", rep.mode == 1 ? "csr" : "matrix-free",
        "hop_entries", (long long)rep.entries,
        "observables", (long long)nobs,
        "setup", double(rep.setup_us) / 1e6,
        "solve", double(rep.solve_us) / 1e6);
    return Py_BuildValue("(NNN)", energy, values, info);
}

static PyMethodDef methods[] = {
    {"solve", py_solve, METH_VARARGS, solve_doc},
    {"expectations", py_expectations, METH_VARARGS, expectations_doc},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "nlce.core._kernel",
    "Modular graded Rayleigh-Schroedinger engine (FLINT).", -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};

PyMODINIT_FUNC PyInit__kernel(void) {
    PyObject *mod = PyModule_Create(&moduledef);
    if (!mod) return nullptr;
    if (PyModule_AddIntConstant(mod, "MAX_SUPPORT", KER_MAX_SUPPORT) < 0 ||
        PyModule_AddIntConstant(mod, "MAX_PARAMS", KER_MAX_PARAMS) < 0 ||
        PyModule_AddStringConstant(mod, "flint_version", FLINT_VERSION) < 0) {
        Py_DECREF(mod);
        return nullptr;
    }
    return mod;
}
