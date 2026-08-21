// Perturbation-theory kernel benchmark: exact rationals vs multimodular.
//
// Reimplements only `gs_series` -- the Mott ground-state Rayleigh-Schroedinger
// recursion of nlce/core/pt.py -- three ways over one shared basis and hop
// graph, so the three numbers differ in arithmetic and in nothing else:
//
//     fmpq    exact rationals, one pass
//     nmod    one word-sized prime
//     multi   enough primes to reconstruct, then CRT + rational reconstruction
//
// States are packed four bits per site and enumerated in BFS layers from unit
// filling, so psi[k] is supported on a prefix of the basis and every loop can
// stop at layer_end[k] instead of scanning the whole space.
//
//     c++ -O3 -std=c++17 pt_bench.cpp -o pt_bench $(pkg-config --cflags --libs flint)

#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpz.h>
#include <flint/fmpq_vec.h>
#include <flint/fmpz_vec.h>
#include <flint/nmod.h>
#include <flint/ulong_extras.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

typedef uint64_t State;

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static inline int occ(State s, int i) { return int((s >> (4 * i)) & 15u); }

// ---------------------------------------------------------------------------
// cluster, basis and hop graph
// ---------------------------------------------------------------------------

struct Cluster {
    int L = 0;
    std::vector<std::pair<int, int>> bonds;
};

// Direct-address index over occupation states.
//
// The hash map that BFS and the CSR build lean on turns out to cost far more
// than the modular solve it feeds, so the alternative is to rank a state
// rather than hash it.  Occupations of N bosons on L sites are compositions of
// N into L parts, which rank into [0, C(N+L-1, L-1)) -- 5.2M slots for 13
// sites, 78M for 15 -- so one uint32 array replaces the map with an O(L)
// arithmetic lookup and no probing.
struct Rank {
    int L = 0, N = 0;
    std::vector<uint64_t> binom;       // (n, k) -> C(n, k), row length K+1
    int K = 0;
    std::vector<uint32_t> slot;        // rank -> basis index, or NOSLOT
    static constexpr uint32_t NOSLOT = 0xffffffffu;

    uint64_t C(int n, int k) const {
        if (k < 0 || n < 0 || k > n) return 0;
        return binom[size_t(n) * (K + 1) + k];
    }

    void init(int L_, int N_) {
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
        slot.assign(size_t(C(N + L - 1, L - 1)), NOSLOT);
    }

    // Colex rank of the composition (n_0, ..., n_{L-1}) of N.
    uint64_t rank(State st) const {
        uint64_t r = 0;
        int S = N;
        for (int i = 0; i + 1 < L; i++) {
            int ni = occ(st, i);
            int parts = L - i - 2;         // parts left after position i
            for (int t = 0; t < ni; t++) r += C(S - t + parts, parts);
            S -= ni;
        }
        return r;
    }
};

struct Basis {
    std::vector<State> states;
    std::vector<uint32_t> layer_end;   // states within <= k hops, k = 0..order
    std::unordered_map<State, uint32_t> index;
    Rank rk;
    bool use_rank = false;
    bool basis_only = false;

    uint32_t find(State s) const {
        if (use_rank) return rk.slot[rk.rank(s)];
        auto it = index.find(s);
        return it == index.end() ? Rank::NOSLOT : it->second;
    }
};

// Diagonal energy split into its integer and its v-proportional part:
//     e0 = e_int + v * e_bond .
struct Diag {
    std::vector<int32_t> e_int;
    std::vector<int32_t> e_bond;
};

static Basis build_basis(const Cluster &cl, int order, bool use_rank) {
    if (cl.L > 15) {
        fprintf(stderr, "4-bit packing needs L <= 15 (got %d)\n", cl.L);
        exit(1);
    }
    Basis b;
    b.use_rank = use_rank;
    if (use_rank) b.rk.init(cl.L, cl.L);
    else b.index.reserve(1u << 20);

    State start = 0;
    for (int i = 0; i < cl.L; i++) start |= State(1) << (4 * i);
    b.states.push_back(start);
    if (use_rank) b.rk.slot[b.rk.rank(start)] = 0;
    else b.index[start] = 0;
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
                    if (nfrom <= 0 || nto >= 15) continue;
                    State ns = st + (State(1) << (4 * to)) -
                               (State(1) << (4 * from));
                    if (use_rank) {
                        uint64_t r = b.rk.rank(ns);
                        if (b.rk.slot[r] == Rank::NOSLOT) {
                            b.rk.slot[r] = uint32_t(b.states.size());
                            b.states.push_back(ns);
                        }
                    } else {
                        if (b.index.emplace(ns, uint32_t(b.states.size())).second)
                            b.states.push_back(ns);
                    }
                }
            }
        }
        lo = hi;
        hi = uint32_t(b.states.size());
        b.layer_end.push_back(hi);
    }
    return b;
}

// CSR hop graph.  The transformed matrix element for moving a boson j -> i is
// n_j, the occupation of the source site in the *source* state, so the
// coefficient depends only on the row and the whole operator is one CSR sweep.
struct Hops {
    std::vector<uint64_t> row_ptr;
    std::vector<uint32_t> dst;
    std::vector<int32_t> coef;
};

static Hops build_hops(const Cluster &cl, const Basis &b) {
    Hops h;
    h.row_ptr.reserve(b.states.size() + 1);
    h.row_ptr.push_back(0);
    for (size_t idx = 0; idx < b.states.size(); idx++) {
        State st = b.states[idx];
        for (auto &e : cl.bonds) {
            int i = e.first, j = e.second;
            int ni = occ(st, i), nj = occ(st, j);
            for (int dir = 0; dir < 2; dir++) {
                int from = dir ? i : j, to = dir ? j : i;
                int nfrom = dir ? ni : nj, nto = dir ? nj : ni;
                if (nfrom <= 0 || nto >= 15) continue;
                State ns = st + (State(1) << (4 * to)) - (State(1) << (4 * from));
                uint32_t d = b.find(ns);
                if (d != Rank::NOSLOT) {
                    h.dst.push_back(d);
                    h.coef.push_back(nfrom);
                }
            }
        }
        h.row_ptr.push_back(h.dst.size());
    }
    return h;
}

static Diag build_diag(const Cluster &cl, const Basis &b) {
    Diag d;
    d.e_int.resize(b.states.size());
    d.e_bond.resize(b.states.size());
    for (size_t idx = 0; idx < b.states.size(); idx++) {
        State st = b.states[idx];
        int ei = 0;
        for (int i = 0; i < cl.L; i++) {
            int n = occ(st, i);
            if (n > 1) ei += n * (n - 1) / 2;
        }
        int eb = 0;
        for (auto &e : cl.bonds)
            eb += (occ(st, e.first) - 1) * (occ(st, e.second) - 1);
        d.e_int[idx] = ei;
        d.e_bond[idx] = eb;
    }
    return d;
}

// ---------------------------------------------------------------------------
// timing record
// ---------------------------------------------------------------------------

struct Times {
    double hop = 0, subtract = 0, resolvent = 0, setup = 0, total = 0;
    double crt = 0, reconstruct = 0;
};

// ---------------------------------------------------------------------------
// exact rational backend
// ---------------------------------------------------------------------------

static void run_fmpq(const Basis &b, const Hops &h, const Diag &dg,
                     slong va, slong vb, int order,
                     std::vector<std::string> &Eout, Times &tm) {
    size_t N = b.states.size();
    double t0 = now();

    // reciprocals 1/(E_D - e0), E_D = 0:  -b / (e_int*b + a*e_bond)
    fmpq *rec = _fmpq_vec_init(N);
    for (size_t i = 1; i < N; i++) {
        fmpz_t num;
        fmpz_init(num);
        fmpz_set_si(num, slong(dg.e_int[i]) * vb + va * slong(dg.e_bond[i]));
        if (fmpz_is_zero(num)) {
            flint_printf("degenerate denominator at state %wu\n", i);
            flint_abort();
        }
        fmpq_set_fmpz_frac(rec + i, num, num);   // placeholder, overwritten
        fmpz_set_si(fmpq_numref(rec + i), -vb);
        fmpz_set(fmpq_denref(rec + i), num);
        fmpq_canonicalise(rec + i);
        fmpz_clear(num);
    }
    tm.setup += now() - t0;

    std::vector<fmpq *> psi(order + 1, nullptr);
    for (int k = 0; k <= order; k++) psi[k] = _fmpq_vec_init(b.layer_end[k]);
    fmpq_one(psi[0] + 0);
    fmpq *acc = _fmpq_vec_init(N);
    fmpq *E = _fmpq_vec_init(order + 1);

    fmpq_t t;
    fmpq_init(t);
    double tstart = now();
    for (int k = 1; k <= order; k++) {
        uint32_t src = b.layer_end[k - 1], dstlim = b.layer_end[k];
        for (uint32_t i = 0; i < dstlim; i++) fmpq_zero(acc + i);

        double ta = now();
        for (uint32_t i = 0; i < src; i++) {
            if (fmpq_is_zero(psi[k - 1] + i)) continue;
            for (uint64_t p = h.row_ptr[i]; p < h.row_ptr[i + 1]; p++) {
                fmpq_mul_si(t, psi[k - 1] + i, h.coef[p]);
                fmpq_add(acc + h.dst[p], acc + h.dst[p], t);
            }
        }
        tm.hop += now() - ta;

        fmpq_set(E + k, acc + 0);

        ta = now();
        for (int m = 1; m < k; m++) {
            if (fmpq_is_zero(E + m)) continue;
            uint32_t lim = b.layer_end[k - m];
            for (uint32_t i = 0; i < lim; i++) {
                if (fmpq_is_zero(psi[k - m] + i)) continue;
                fmpq_mul(t, E + m, psi[k - m] + i);
                fmpq_sub(acc + i, acc + i, t);
            }
        }
        tm.subtract += now() - ta;

        ta = now();
        fmpq_zero(acc + 0);                       // projector Q
        for (uint32_t i = 1; i < dstlim; i++) {
            if (fmpq_is_zero(acc + i)) continue;
            fmpq_mul(psi[k] + i, acc + i, rec + i);
        }
        tm.resolvent += now() - ta;
    }
    tm.total += now() - tstart;

    Eout.clear();
    for (int k = 0; k <= order; k++) {
        char *s = fmpq_get_str(nullptr, 10, E + k);
        Eout.push_back(s);
        flint_free(s);
    }

    fmpq_clear(t);
    for (int k = 0; k <= order; k++) _fmpq_vec_clear(psi[k], b.layer_end[k]);
    _fmpq_vec_clear(acc, N);
    _fmpq_vec_clear(E, order + 1);
    _fmpq_vec_clear(rec, N);
}

// ---------------------------------------------------------------------------
// single-prime modular backend
// ---------------------------------------------------------------------------

// Returns false if p is a bad prime: it divides the denominator of v, or some
// resolvent denominator that is nonzero over Q vanishes mod p.  A bad prime is
// discarded and another one used; it never means a physical degeneracy.
static bool run_nmod(const Basis &b, const Hops &h, const Diag &dg,
                     slong va, slong vb, int order, ulong p,
                     std::vector<ulong> &Eout, Times &tm) {
    size_t N = b.states.size();
    nmod_t mod;
    nmod_init(&mod, p);
    if (vb % slong(p) == 0) return false;

    double t0 = now();
    std::vector<ulong> rec(N, 0);
    {
        ulong vbm = nmod_set_si(vb, mod);
        ulong vam = nmod_set_si(va, mod);
        for (size_t i = 1; i < N; i++) {
            ulong x = nmod_add(nmod_mul(nmod_set_si(dg.e_int[i], mod), vbm, mod),
                               nmod_mul(vam, nmod_set_si(dg.e_bond[i], mod), mod),
                               mod);
            if (x == 0) return false;             // bad prime, not a degeneracy
            rec[i] = nmod_mul(nmod_neg(vbm, mod), n_invmod(x, p), mod);
        }
    }
    tm.setup += now() - t0;

    std::vector<std::vector<ulong>> psi(order + 1);
    for (int k = 0; k <= order; k++) psi[k].assign(b.layer_end[k], 0);
    psi[0][0] = 1 % p;
    std::vector<ulong> acc(N, 0);
    std::vector<ulong> E(order + 1, 0);

    double tstart = now();
    for (int k = 1; k <= order; k++) {
        uint32_t src = b.layer_end[k - 1], dstlim = b.layer_end[k];
        std::fill(acc.begin(), acc.begin() + dstlim, 0);

        double ta = now();
        for (uint32_t i = 0; i < src; i++) {
            ulong a = psi[k - 1][i];
            if (!a) continue;
            for (uint64_t q = h.row_ptr[i]; q < h.row_ptr[i + 1]; q++) {
                ulong t = nmod_mul(a, ulong(h.coef[q]), mod);
                acc[h.dst[q]] = nmod_add(acc[h.dst[q]], t, mod);
            }
        }
        tm.hop += now() - ta;

        E[k] = acc[0];

        ta = now();
        for (int m = 1; m < k; m++) {
            if (!E[m]) continue;
            uint32_t lim = b.layer_end[k - m];
            const ulong *pm = psi[k - m].data();
            for (uint32_t i = 0; i < lim; i++) {
                if (!pm[i]) continue;
                acc[i] = nmod_sub(acc[i], nmod_mul(E[m], pm[i], mod), mod);
            }
        }
        tm.subtract += now() - ta;

        ta = now();
        acc[0] = 0;
        ulong *pk = psi[k].data();
        for (uint32_t i = 1; i < dstlim; i++)
            if (acc[i]) pk[i] = nmod_mul(acc[i], rec[i], mod);
        tm.resolvent += now() - ta;
    }
    tm.total += now() - tstart;
    Eout = E;
    return true;
}

// ---------------------------------------------------------------------------
// multimodular: primes, CRT, rational reconstruction
// ---------------------------------------------------------------------------

static void run_multi(const Basis &b, const Hops &h, const Diag &dg,
                      slong va, slong vb, int order, int nprimes,
                      ulong pstart, std::vector<std::string> &Eout, Times &tm,
                      int &used, int &bad) {
    fmpz *resid = _fmpz_vec_init(order + 1);
    fmpz_t M;
    fmpz_init(M);
    fmpz_one(M);

    ulong p = pstart;
    used = 0;
    bad = 0;
    fmpq *prev = _fmpq_vec_init(order + 1);
    fmpq *cur = _fmpq_vec_init(order + 1);
    bool have_prev = false;

    while (used < nprimes) {
        p = n_nextprime(p, 1);
        std::vector<ulong> E;
        Times t1;
        if (!run_nmod(b, h, dg, va, vb, order, p, E, t1)) {
            bad++;
            continue;
        }
        tm.hop += t1.hop;
        tm.subtract += t1.subtract;
        tm.resolvent += t1.resolvent;
        tm.setup += t1.setup;
        tm.total += t1.total;

        double ta = now();
        // Residues are kept in [0, M): fmpq_reconstruct_fmpz reads its input
        // that way, and handing it the symmetric representative (CRT sign=1)
        // makes it return a wrong rational while still reporting success.
        if (used == 0) {
            // fmpz_CRT_ui also requires both moduli to exceed 1, so the first
            // prime seeds the residues directly
            for (int k = 0; k <= order; k++) fmpz_set_ui(resid + k, E[k]);
            fmpz_set_ui(M, p);
        } else {
            for (int k = 0; k <= order; k++)
                fmpz_CRT_ui(resid + k, resid + k, M, E[k], p, 0);
            fmpz_mul_ui(M, M, p);
        }
        tm.crt += now() - ta;
        used++;

        // stop as soon as reconstruction repeats itself: two different moduli
        // giving the same rational is the standard termination test
        ta = now();
        bool ok = true;
        for (int k = 0; k <= order; k++)
            if (!fmpq_reconstruct_fmpz(cur + k, resid + k, M)) ok = false;
        tm.reconstruct += now() - ta;

        bool same = ok && have_prev;
        int differs = -1;
        for (int k = 0; same && k <= order; k++)
            if (!fmpq_equal(cur + k, prev + k)) { same = false; differs = k; }

        if (getenv("PT_BENCH_DEBUG")) {
            flint_printf("  prime %d p=%wu residues", used, p);
            for (int k = 0; k <= order; k++) flint_printf(" %wu", E[k]);
            flint_printf("\n");
            char *s = fmpq_get_str(nullptr, 10, cur + order);
            flint_printf("    ok=%d differs_at=%d E[%d]=%s\n",
                         int(ok), differs, order, s);
            flint_free(s);
        }
        if (same) {
            for (int k = 0; k <= order; k++) {
                char *s = fmpq_get_str(nullptr, 10, cur + k);
                Eout.push_back(s);
                flint_free(s);
            }
            break;
        }
        if (ok) {
            for (int k = 0; k <= order; k++) fmpq_set(prev + k, cur + k);
            have_prev = true;
        }
    }

    if (Eout.empty()) {
        for (int k = 0; k <= order; k++) {
            char *s = fmpq_get_str(nullptr, 10, prev + k);
            Eout.push_back(s);
            flint_free(s);
        }
    }
    _fmpq_vec_clear(prev, order + 1);
    _fmpq_vec_clear(cur, order + 1);
    _fmpz_vec_clear(resid, order + 1);
    fmpz_clear(M);
}

// ---------------------------------------------------------------------------

static Cluster load_cluster(const char *path, int sites, const char *key_name) {
    // clusters.json is a flat {"<s>": {"nsites": s, "edges": [[i,j],...]}};
    // scanning for the key avoids pulling in a JSON library for four fields.
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    std::string txt;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) txt.append(buf, n);
    fclose(f);

    char key[64];
    if (key_name) snprintf(key, sizeof key, "\"%s\":", key_name);
    else snprintf(key, sizeof key, "\"%d\":", sites);
    size_t at = txt.find(key);
    if (at == std::string::npos) { fprintf(stderr, "no cluster %s\n", key); exit(1); }
    size_t eat = txt.find("\"edges\"", at);
    if (eat == std::string::npos) { fprintf(stderr, "no edges for %d\n", sites); exit(1); }
    size_t lb = txt.find('[', eat);

    // walk to the matching bracket rather than guessing at ']' positions: the
    // edge list is nested one level deep and json.dump puts newlines in it
    int depth = 0;
    size_t rb = lb;
    for (size_t q = lb; q < txt.size(); q++) {
        if (txt[q] == '[') depth++;
        else if (txt[q] == ']' && --depth == 0) { rb = q; break; }
    }

    Cluster cl;
    cl.L = sites;
    size_t q = lb + 1;
    while (q < rb) {
        size_t o = txt.find('[', q);
        if (o == std::string::npos || o >= rb) break;
        int i, j;
        if (sscanf(txt.c_str() + o, "[ %d , %d ]", &i, &j) != 2) {
            fprintf(stderr, "bad edge near offset %zu\n", o);
            exit(1);
        }
        cl.bonds.push_back({i, j});
        q = txt.find(']', o) + 1;
    }
    if (cl.bonds.empty()) { fprintf(stderr, "parsed no edges\n"); exit(1); }
    return cl;
}

int main(int argc, char **argv) {
    int sites = 9, order = 8, nprimes = 64;
    slong va = 0, vb = 1;
    const char *backend = "all";
    const char *path = "bench/clusters.json";
    const char *key_name = nullptr;
    bool use_rank = false;
    bool basis_only = false;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--sites")) sites = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--order")) order = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--backend")) backend = argv[++i];
        else if (!strcmp(argv[i], "--clusters")) path = argv[++i];
        else if (!strcmp(argv[i], "--primes")) nprimes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rank")) use_rank = true;
        else if (!strcmp(argv[i], "--key")) key_name = argv[++i];
        else if (!strcmp(argv[i], "--basis-only")) basis_only = true;
        else if (!strcmp(argv[i], "--v")) {
            const char *s = argv[++i];
            if (strchr(s, '/')) sscanf(s, "%ld/%ld", &va, &vb);
            else { va = atol(s); vb = 1; }
        }
    }

    Cluster cl = load_cluster(path, sites, key_name);
    printf("cluster: %d sites, %zu bonds   order %d   v=%ld/%ld\n",
           cl.L, cl.bonds.size(), order, va, vb);

    double t0 = now();
    Basis b = build_basis(cl, order, use_rank);
    double t_basis = now() - t0;
    if (basis_only) {
        // Sizing run: the CSR alone would be tens of GB at the largest sizes,
        // so report what the basis costs before trying to build it.
        printf("basis %zu states  [%.3fs]  index=%s\n", b.states.size(),
               t_basis, use_rank ? "rank" : "hash");
        printf("layers:");
        for (int k = 0; k <= order; k++) printf(" %u", b.layer_end[k]);
        printf("\n");
        uint64_t psi_words = 0;
        for (int k = 0; k <= order; k++) psi_words += b.layer_end[k];
        uint64_t edges_est = 0;
        for (size_t idx = 0; idx < b.states.size(); idx++) {
            State st = b.states[idx];
            for (auto &e : cl.bonds) {
                if (occ(st, e.second) > 0 && occ(st, e.first) < 15) edges_est++;
                if (occ(st, e.first) > 0 && occ(st, e.second) < 15) edges_est++;
            }
        }
        printf("psi vectors %.2f GB per prime; CSR would be %.2f GB "
               "(%llu entries at 8 B)\n",
               double(psi_words) * 8 / 1e9, double(edges_est) * 8 / 1e9,
               (unsigned long long)edges_est);
        return 0;
    }
    t0 = now();
    Hops h = build_hops(cl, b);
    double t_hops = now() - t0;
    Diag dg = build_diag(cl, b);

    printf("basis %zu states, %zu hop entries   [basis %.3fs, csr %.3fs]  index=%s\n",
           b.states.size(), h.dst.size(), t_basis, t_hops,
           use_rank ? "rank" : "hash");
    printf("layers:");
    for (int k = 0; k <= order; k++) printf(" %u", b.layer_end[k]);
    printf("\n");
    double mem_nmod = double(b.states.size()) * 8 * (order + 2) / 1e9;
    printf("dense nmod vectors would be %.2f GB per prime (all orders resident)\n",
           mem_nmod);
    fflush(stdout);

    bool all = !strcmp(backend, "all");
    // "prod" is the pair a production run would actually use, sharing the one
    // basis build; fmpq at the sizes that matters for is hours and many GB
    bool prod = !strcmp(backend, "prod");

    if (all || !strcmp(backend, "fmpq")) {
        std::vector<std::string> E;
        Times tm;
        run_fmpq(b, h, dg, va, vb, order, E, tm);
        printf("\n[fmpq]  total %.3fs  (setup %.3f hop %.3f sub %.3f res %.3f)\n",
               tm.total, tm.setup, tm.hop, tm.subtract, tm.resolvent);
        for (int k = 0; k <= order; k++)
            printf("  E[%d] = %s\n", k, E[k].c_str());
        fflush(stdout);
    }

    if (all || prod || !strcmp(backend, "nmod")) {
        std::vector<ulong> E;
        Times tm;
        ulong p = n_nextprime(UWORD(1) << 61, 1);
        bool ok = run_nmod(b, h, dg, va, vb, order, p, E, tm);
        printf("\n[nmod]  one prime p=%lu ok=%d  total %.3fs  "
               "(setup %.3f hop %.3f sub %.3f res %.3f)\n",
               p, int(ok), tm.total, tm.setup, tm.hop, tm.subtract, tm.resolvent);
        fflush(stdout);
    }

    if (all || prod || !strcmp(backend, "multi")) {
        std::vector<std::string> E;
        Times tm;
        int used = 0, bad = 0;
        run_multi(b, h, dg, va, vb, order, nprimes, UWORD(1) << 61, E, tm,
                  used, bad);
        printf("\n[multi] %d primes (%d bad)  total %.3fs  "
               "(setup %.3f hop %.3f sub %.3f res %.3f crt %.3f recon %.3f)\n",
               used, bad, tm.total + tm.crt + tm.reconstruct, tm.setup, tm.hop,
               tm.subtract, tm.resolvent, tm.crt, tm.reconstruct);
        for (size_t k = 0; k < E.size(); k++)
            printf("  E[%zu] = %s\n", k, E[k].c_str());
    }
    return 0;
}
