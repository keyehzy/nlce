// Multimodular Mott ground-state perturbation theory for one cluster.
//
// The same Rayleigh-Schroedinger recursion as `nlce.core.pt.Cluster.gs_series`,
// solved modulo a sequence of word-sized primes and lifted back to Q by CRT and
// rational reconstruction.  Exact rational arithmetic is the whole cost of the
// Python version: the coefficients grow to hundreds of bits while every state
// amplitude is a Fraction, and the resolvent divides exactly once per state per
// order.  Modulo p the resolvent denominators are inverted once per prime and
// every amplitude is a machine word.
//
// The series is a rational function of v = V/U with integer-bounded numerator
// and denominator, so a large enough product of primes determines it; the run
// stops as soon as two successive moduli reconstruct the same series.
//
// Built by nlce.core.ptfast, which is also the only intended caller:
//
//     c++ -O3 -std=c++17 -shared -fPIC pt_kernel.cpp -o libnlce_pt.so \
//         $(pkg-config --cflags --libs flint)

#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz.h>
#include <flint/fmpz_vec.h>
#include <flint/nmod.h>
#include <flint/ulong_extras.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define NLCE_PT_OK 0
#define NLCE_PT_EINVAL -1
#define NLCE_PT_ETOOBIG -2
#define NLCE_PT_EDEGENERATE -3
#define NLCE_PT_ENOCONVERGE -4
#define NLCE_PT_EMEMORY -5
#define NLCE_PT_EOVERFLOW -6

// Occupations are packed four bits per site, so a cluster holds at most 15
// sites and no site may hold more than 15 bosons.  At unit filling the two
// limits are the same one: N = L bosons cannot pile more than L <= 15 deep.
#define NLCE_PT_MAX_SITES 15

typedef uint64_t State;

static inline int occ(State s, int i) { return int((s >> (4 * i)) & 15u); }

static inline int64_t now_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(
               steady_clock::now().time_since_epoch()).count();
}

// FLINT spells this differently across versions; the reduction is two lines.
static inline ulong mod_si(int64_t x, const nmod_t &mod) {
    ulong a = x < 0 ? ulong(-(x + 1)) + 1u : ulong(x);
    ulong r = n_mod2_preinv(a, mod.n, mod.ninv);
    return (x < 0 && r) ? mod.n - r : r;
}

// ---------------------------------------------------------------------------
// direct-address index over occupation states
// ---------------------------------------------------------------------------

// Occupations of N bosons on L sites are compositions of N into L parts, which
// rank into [0, C(N+L-1, L-1)) -- 5.2M slots at 13 sites, 78M at 15.  A flat
// uint32 array indexed by that rank replaces the hash map the states would
// otherwise need, which matters because with a modular solve the basis build
// is the dominant cost rather than an incidental one.
struct Rank {
    int L = 0, N = 0, K = 0;
    std::vector<uint64_t> binom;
    std::vector<uint64_t> off;         // (site, bosons left, occupation)
    std::vector<uint32_t> slot;
    static constexpr uint32_t NOSLOT = 0xffffffffu;

    uint64_t C(int n, int k) const {
        if (k < 0 || n < 0 || k > n) return 0;
        return binom[size_t(n) * (K + 1) + k];
    }

    bool init(int L_, int N_) {
        L = L_;
        N = N_;
        K = L;
        int maxn = N + L;
        binom.assign(size_t(maxn + 1) * (K + 1), 0);
        for (int n = 0; n <= maxn; n++) {
            binom[size_t(n) * (K + 1)] = 1;
            for (int k = 1; k <= K && k <= n; k++)
                binom[size_t(n) * (K + 1) + k] =
                    binom[size_t(n - 1) * (K + 1) + k - 1] +
                    binom[size_t(n - 1) * (K + 1) + k];
        }
        // The per-site contribution to the rank is a sum over occupations below
        // the current one.  Ranking runs once per hop in the matrix-free solve,
        // so that sum is tabulated -- a few thousand words -- rather than
        // recomputed, which turns rank() into L-1 lookups.
        size_t w = size_t(N + 1);
        off.assign(size_t(L) * w * w, 0);
        for (int i = 0; i + 1 < L; i++) {
            int parts = L - i - 2;
            for (int S = 0; S <= N; S++) {
                uint64_t acc = 0;
                for (int n = 0; n <= S; n++) {
                    off[(size_t(i) * w + S) * w + n] = acc;
                    acc += C(S - n + parts, parts);
                }
            }
        }
        uint64_t nslots = C(N + L - 1, L - 1);
        if (nslots > (uint64_t(1) << 33)) return false;
        slot.assign(size_t(nslots), NOSLOT);
        return true;
    }

    // colex rank of the composition (n_0, ..., n_{L-1}) of N
    uint64_t rank(State st) const {
        uint64_t r = 0;
        size_t w = size_t(N + 1);
        int S = N;
        for (int i = 0; i + 1 < L; i++) {
            int ni = occ(st, i);
            r += off[(size_t(i) * w + S) * w + ni];
            S -= ni;
        }
        return r;
    }
};

struct Cluster {
    int L = 0;
    std::vector<std::pair<int, int>> bonds;
};

struct Basis {
    std::vector<State> states;
    std::vector<uint32_t> layer_end;   // states within <= k hops, k = 0..order
    Rank rk;
};

// Diagonal energy split into its integer and its v-proportional part,
//     e0 = e_int + v * e_bond,
// so that a rational v = a/b can be reduced into F_p per prime without ever
// forming e0 itself.
struct Diag {
    std::vector<int32_t> e_int;
    std::vector<int32_t> e_bond;
};

// BFS in hop layers from unit filling.  psi[k] is supported on states within k
// hops, so every loop over order k can stop at layer_end[k] rather than
// scanning the whole basis.
static int build_basis(const Cluster &cl, int order, Basis &b) {
    if (!b.rk.init(cl.L, cl.L)) return NLCE_PT_EMEMORY;

    State start = 0;
    for (int i = 0; i < cl.L; i++) start |= State(1) << (4 * i);
    b.states.push_back(start);
    b.rk.slot[b.rk.rank(start)] = 0;
    b.layer_end.push_back(1);

    uint32_t lo = 0, hi = 1;
    for (int k = 1; k <= order; k++) {
        for (uint32_t idx = lo; idx < hi; idx++) {
            State st = b.states[idx];
            for (auto &e : cl.bonds) {
                int i = e.first, j = e.second;
                int ni = occ(st, i), nj = occ(st, j);
                for (int dir = 0; dir < 2; dir++) {
                    int from = dir ? i : j, to = dir ? j : i;
                    int nfrom = dir ? ni : nj, nto = dir ? nj : ni;
                    if (nfrom <= 0) continue;
                    if (nto >= 15) return NLCE_PT_EOVERFLOW;
                    State ns = st + (State(1) << (4 * to)) -
                               (State(1) << (4 * from));
                    uint64_t r = b.rk.rank(ns);
                    if (b.rk.slot[r] == Rank::NOSLOT) {
                        if (b.states.size() >= Rank::NOSLOT - 1)
                            return NLCE_PT_EMEMORY;
                        b.rk.slot[r] = uint32_t(b.states.size());
                        b.states.push_back(ns);
                    }
                }
            }
        }
        lo = hi;
        hi = uint32_t(b.states.size());
        b.layer_end.push_back(hi);
    }
    return NLCE_PT_OK;
}

// CSR hop graph.  In the similarity-transformed basis the matrix element for
// moving a boson from j to i is n_j, the occupation of the *source* site in the
// *source* state, so the coefficient depends only on the row.
struct Hops {
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> dst;
    std::vector<int32_t> coef;
};

// Only rows that psi is ever supported on need storing: the solve applies the
// hop operator to psi[k-1], which lives within order-1 hops.
static uint32_t hop_rows(const Basis &b, int order) {
    return order >= 1 ? b.layer_end[order - 1] : 0;
}

static uint64_t count_hops(const Cluster &cl, const Basis &b, uint32_t rows) {
    uint64_t n = 0;
    for (uint32_t idx = 0; idx < rows; idx++) {
        State st = b.states[idx];
        for (auto &e : cl.bonds) {
            if (occ(st, e.second) > 0) n++;
            if (occ(st, e.first) > 0) n++;
        }
    }
    return n;
}

static void build_hops(const Cluster &cl, const Basis &b, uint32_t rows,
                       Hops &h) {
    h.row_ptr.reserve(size_t(rows) + 1);
    h.row_ptr.push_back(0);
    for (uint32_t idx = 0; idx < rows; idx++) {
        State st = b.states[idx];
        for (auto &e : cl.bonds) {
            int i = e.first, j = e.second;
            int ni = occ(st, i), nj = occ(st, j);
            for (int dir = 0; dir < 2; dir++) {
                int from = dir ? i : j, to = dir ? j : i;
                int nfrom = dir ? ni : nj;
                if (nfrom <= 0) continue;
                State ns = st + (State(1) << (4 * to)) - (State(1) << (4 * from));
                h.dst.push_back(b.rk.slot[b.rk.rank(ns)]);
                h.coef.push_back(nfrom);
            }
        }
        h.row_ptr.push_back(h.dst.size());
    }
}

static void build_diag(const Cluster &cl, const Basis &b, Diag &d) {
    size_t n = b.states.size();
    d.e_int.resize(n);
    d.e_bond.resize(n);
    for (size_t idx = 0; idx < n; idx++) {
        State st = b.states[idx];
        int ei = 0;
        for (int i = 0; i < cl.L; i++) {
            int m = occ(st, i);
            if (m > 1) ei += m * (m - 1) / 2;
        }
        int eb = 0;
        for (auto &e : cl.bonds)
            eb += (occ(st, e.first) - 1) * (occ(st, e.second) - 1);
        d.e_int[idx] = ei;
        d.e_bond[idx] = eb;
    }
}

// A denominator that vanishes over Q is a physical degeneracy and must stop the
// run; one that vanishes only modulo p is a bad prime and must not.  The two
// are told apart here, once, in exact integer arithmetic.
static int check_degenerate(const Diag &dg, int64_t va, int64_t vb,
                            size_t nstates, int64_t *where) {
    for (size_t i = 1; i < nstates; i++) {
        int64_t d = int64_t(dg.e_int[i]) * vb + va * int64_t(dg.e_bond[i]);
        if (d == 0) {
            *where = int64_t(i);
            return NLCE_PT_EDEGENERATE;
        }
    }
    return NLCE_PT_OK;
}

// ---------------------------------------------------------------------------
// one prime
// ---------------------------------------------------------------------------

// Returns false if p is a bad prime: it divides the denominator of v, or some
// resolvent denominator that is nonzero over Q vanishes modulo p.  Neither is a
// physical statement -- discard the prime and use another.
static bool solve_prime(const Cluster &cl, const Basis &b, const Hops *h,
                        const Diag &dg, int64_t va, int64_t vb, int order,
                        ulong p, std::vector<ulong> &Eout) {
    size_t N = b.states.size();
    nmod_t mod;
    nmod_init(&mod, p);
    if (mod_si(vb, mod) == 0) return false;

    std::vector<ulong> rec(N, 0);
    ulong vbm = mod_si(vb, mod), vam = mod_si(va, mod);
    ulong nvbm = nmod_neg(vbm, mod);
    for (size_t i = 1; i < N; i++) {
        ulong x = nmod_add(nmod_mul(mod_si(dg.e_int[i], mod), vbm, mod),
                           nmod_mul(vam, mod_si(dg.e_bond[i], mod), mod), mod);
        if (x == 0) return false;
        rec[i] = nmod_mul(nvbm, n_invmod(x, p), mod);
    }

    std::vector<std::vector<ulong>> psi(order + 1);
    for (int k = 0; k <= order; k++) psi[k].assign(b.layer_end[k], 0);
    psi[0][0] = 1 % p;
    std::vector<ulong> acc(N, 0);
    std::vector<ulong> E(order + 1, 0);

    for (int k = 1; k <= order; k++) {
        uint32_t src = b.layer_end[k - 1], dstlim = b.layer_end[k];
        std::fill(acc.begin(), acc.begin() + dstlim, 0);

        const ulong *pk1 = psi[k - 1].data();
        if (h) {
            for (uint32_t i = 0; i < src; i++) {
                ulong a = pk1[i];
                if (!a) continue;
                for (uint64_t q = h->row_ptr[i]; q < h->row_ptr[i + 1]; q++)
                    acc[h->dst[q]] = nmod_add(
                        acc[h->dst[q]], nmod_mul(a, ulong(h->coef[q]), mod), mod);
            }
        } else {
            // matrix-free: regenerate the row instead of storing it.  Ranking
            // makes the destination lookup pure integer arithmetic, and at 15
            // sites the CSR would be 8-18 GB per cluster.
            for (uint32_t i = 0; i < src; i++) {
                ulong a = pk1[i];
                if (!a) continue;
                State st = b.states[i];
                for (auto &e : cl.bonds) {
                    int u = e.first, w = e.second;
                    int nu = occ(st, u), nw = occ(st, w);
                    if (nw > 0) {
                        State ns = st + (State(1) << (4 * u)) -
                                   (State(1) << (4 * w));
                        uint32_t d = b.rk.slot[b.rk.rank(ns)];
                        acc[d] = nmod_add(acc[d],
                                          nmod_mul(a, ulong(nw), mod), mod);
                    }
                    if (nu > 0) {
                        State ns = st + (State(1) << (4 * w)) -
                                   (State(1) << (4 * u));
                        uint32_t d = b.rk.slot[b.rk.rank(ns)];
                        acc[d] = nmod_add(acc[d],
                                          nmod_mul(a, ulong(nu), mod), mod);
                    }
                }
            }
        }

        E[k] = acc[0];

        for (int m = 1; m < k; m++) {
            if (!E[m]) continue;
            uint32_t lim = b.layer_end[k - m];
            const ulong *pm = psi[k - m].data();
            for (uint32_t i = 0; i < lim; i++)
                if (pm[i]) acc[i] = nmod_sub(acc[i], nmod_mul(E[m], pm[i], mod), mod);
        }

        acc[0] = 0;                                // projector Q
        ulong *pk = psi[k].data();
        for (uint32_t i = 1; i < dstlim; i++)
            if (acc[i]) pk[i] = nmod_mul(acc[i], rec[i], mod);
    }
    Eout.swap(E);
    return true;
}

// ---------------------------------------------------------------------------
// C entry point
// ---------------------------------------------------------------------------

extern "C" {

const char *nlce_pt_version(void) { return "1"; }

void nlce_pt_free(char *p) { free(p); }

// mode: 0 auto, 1 CSR, 2 matrix-free.
// stats (>= 8 entries, may be null): primes used, primes rejected, basis
// states, mode used, hop entries, setup us, solve us, offending state.
int nlce_pt_gs_series(int L, int nbonds, const int32_t *bonds, int order,
                      int64_t va, int64_t vb, int mode, int prime_bits,
                      int max_primes, double csr_budget_gb, char **out,
                      int64_t *stats) {
    if (stats)
        for (int i = 0; i < 8; i++) stats[i] = 0;
    if (!out) return NLCE_PT_EINVAL;
    *out = nullptr;
    if (L < 1 || nbonds < 0 || order < 0 || !bonds) return NLCE_PT_EINVAL;
    if (vb == 0 || max_primes < 1) return NLCE_PT_EINVAL;
    if (prime_bits < 3 || prime_bits > 62) return NLCE_PT_EINVAL;
    if (mode < 0 || mode > 2) return NLCE_PT_EINVAL;
    // e_int <= 105 and |e_bond| <= 196 * nbonds at L = 15, so this keeps the
    // exact denominator test below inside int64
    if (va > (int64_t(1) << 40) || va < -(int64_t(1) << 40) ||
        vb > (int64_t(1) << 40) || vb < -(int64_t(1) << 40))
        return NLCE_PT_EINVAL;
    if (L > NLCE_PT_MAX_SITES) return NLCE_PT_ETOOBIG;

    Cluster cl;
    cl.L = L;
    for (int e = 0; e < nbonds; e++) {
        int i = bonds[2 * e], j = bonds[2 * e + 1];
        if (i < 0 || j < 0 || i >= L || j >= L || i == j) return NLCE_PT_EINVAL;
        cl.bonds.push_back({i < j ? i : j, i < j ? j : i});
    }
    if (vb < 0) { va = -va; vb = -vb; }

    int64_t t0 = now_us();
    Basis b;
    int err = build_basis(cl, order, b);
    if (err != NLCE_PT_OK) return err;
    Diag dg;
    build_diag(cl, b, dg);

    int64_t where = 0;
    err = check_degenerate(dg, va, vb, b.states.size(), &where);
    if (err != NLCE_PT_OK) {
        if (stats) stats[7] = where;
        return err;
    }

    uint32_t rows = hop_rows(b, order);
    uint64_t nhops = count_hops(cl, b, rows);
    // 12 bytes per CSR entry plus the row pointers; matrix-free trades that for
    // an O(L) rank evaluation per entry on every prime
    double csr_gb = (double(nhops) * 12 + double(rows) * 8) / 1e9;
    bool use_csr = (mode == 1) || (mode == 0 && csr_gb <= csr_budget_gb);

    Hops h;
    if (use_csr) build_hops(cl, b, rows, h);
    int64_t t_setup = now_us() - t0;

    if (stats) {
        stats[2] = int64_t(b.states.size());
        stats[3] = use_csr ? 1 : 2;
        stats[4] = use_csr ? int64_t(nhops) : 0;
        stats[5] = t_setup;
    }

    int64_t t1 = now_us();
    fmpz *resid = _fmpz_vec_init(order + 1);
    fmpz_t M;
    fmpz_init(M);
    fmpq *prev = _fmpq_vec_init(order + 1);
    fmpq *cur = _fmpq_vec_init(order + 1);

    int used = 0, bad = 0;
    bool have_prev = false, done = false;
    ulong p = UWORD(1) << (prime_bits - 1);
    for (int tries = 0; tries < max_primes && !done; tries++) {
        p = n_nextprime(p, 1);
        std::vector<ulong> E;
        if (!solve_prime(cl, b, use_csr ? &h : nullptr, dg, va, vb, order, p, E)) {
            bad++;
            continue;
        }
        // Residues are kept in [0, M): fmpq_reconstruct_fmpz reads its input
        // that way, and handing it the symmetric representative returns a wrong
        // rational while still reporting success.  fmpz_CRT_ui also wants both
        // moduli above 1, so the first prime seeds the residues directly.
        if (used == 0) {
            for (int k = 0; k <= order; k++) fmpz_set_ui(resid + k, E[k]);
            fmpz_set_ui(M, p);
        } else {
            for (int k = 0; k <= order; k++)
                fmpz_CRT_ui(resid + k, resid + k, M, E[k], p, 0);
            fmpz_mul_ui(M, M, p);
        }
        used++;

        // Two different moduli reconstructing the same series is the standard
        // termination test; a single successful reconstruction means nothing,
        // since it succeeds from the first prime on whatever the residue.
        bool ok = true;
        for (int k = 0; k <= order; k++)
            if (!fmpq_reconstruct_fmpz(cur + k, resid + k, M)) ok = false;
        if (ok && have_prev) {
            done = true;
            for (int k = 0; k <= order; k++)
                if (!fmpq_equal(cur + k, prev + k)) { done = false; break; }
        }
        if (ok && !done) {
            for (int k = 0; k <= order; k++) fmpq_set(prev + k, cur + k);
            have_prev = true;
        }
    }

    int rc = NLCE_PT_OK;
    if (done) {
        // Never fall back to the last reconstruction that merely succeeded:
        // without the agreement test it is not an answer, and returning it
        // would corrupt silently rather than fail.
        std::string txt;
        for (int k = 0; k <= order; k++) {
            char *s = fmpq_get_str(nullptr, 10, cur + k);
            txt += s;
            txt += '\n';
            flint_free(s);
        }
        *out = (char *)malloc(txt.size() + 1);
        if (*out) memcpy(*out, txt.c_str(), txt.size() + 1);
        else rc = NLCE_PT_EMEMORY;
    } else {
        rc = NLCE_PT_ENOCONVERGE;
    }

    if (stats) {
        stats[0] = used;
        stats[1] = bad;
        stats[6] = now_us() - t1;
    }
    _fmpq_vec_clear(prev, order + 1);
    _fmpq_vec_clear(cur, order + 1);
    _fmpz_vec_clear(resid, order + 1);
    fmpz_clear(M);
    return rc;
}

}  // extern "C"
