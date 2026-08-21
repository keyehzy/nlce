// Geometry benchmark: site-cluster enumeration, classification and pair sums.
//
// Mirrors `nlce/expansion/geometry.py::_build` for site clusters on the
// triangular lattice -- the phase the PT benchmark deliberately left alone.
// The three parts it times are the three the Python profile separates:
//
//     enumerate   grow connected site sets, dedup by canonical site key
//     classify    graph certificate per cluster (individualisation-refinement)
//     accp        the pair table, keyed by canonical displacement
//
// Certificates use the same bit convention as nlce.core.graphs, and the pair
// weights the same orbit/disp_orbit ratio, so the totals can be compared
// against the Python build directly (see bench/validate_geom.py).
//
//     c++ -O3 -std=c++17 geom_bench.cpp -o geom_bench

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef std::array<int, 2> Site;
typedef std::array<int, 4> Mat;

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// lattice
// ---------------------------------------------------------------------------

static Site apply_m(const Mat &m, const Site &s) {
    return {m[0] * s[0] + m[1] * s[1], m[2] * s[0] + m[3] * s[1]};
}

static Mat mul(const Mat &p, const Mat &q) {
    return {p[0] * q[0] + p[1] * q[2], p[0] * q[1] + p[1] * q[3],
            p[2] * q[0] + p[3] * q[2], p[2] * q[1] + p[3] * q[3]};
}

struct Lattice {
    std::vector<Site> dirs;
    std::vector<Mat> pg;

    // The 12 elements of D6 generated exactly as nlce.core.lattice does, from
    // the 60-degree rotation and the mirror about e1, then sorted.
    static Lattice triangular() {
        Lattice L;
        L.dirs = {{1, 0}, {0, 1}, {1, -1}};
        Mat R6 = {0, -1, 1, 1}, M = {1, 1, 0, -1};
        std::vector<Mat> gens = {R6, M};
        std::vector<Mat> G = {{1, 0, 0, 1}};
        std::vector<Mat> frontier = G;
        while (!frontier.empty()) {
            std::vector<Mat> nxt;
            for (auto &g : frontier)
                for (auto &h : gens) {
                    Mat x = mul(g, h);
                    if (std::find(G.begin(), G.end(), x) == G.end()) {
                        G.push_back(x);
                        nxt.push_back(x);
                    }
                }
            frontier = nxt;
        }
        std::sort(G.begin(), G.end());
        L.pg = G;
        return L;
    }

    void neighbours(const Site &s, std::vector<Site> &out) const {
        out.clear();
        for (auto &d : dirs) {
            out.push_back({s[0] + d[0], s[1] + d[1]});
            out.push_back({s[0] - d[0], s[1] - d[1]});
        }
    }
};

// ---------------------------------------------------------------------------
// canonical site sets
// ---------------------------------------------------------------------------

// Canonical form of a site set: minimised over the point group, each image
// translated so its smallest site sits at the origin.  Packed one signed byte
// per coordinate, matching the Python encoding.
static std::string canon_sites(const Lattice &L, const std::vector<Site> &sites) {
    // The minimum is taken over *signed* coordinates, as the Python does.
    // Comparing the packed bytes instead would order 0xFF as 255 rather than
    // -1 and pick a different representative -- still a consistent
    // canonicalisation, so cluster and class counts would come out right, but
    // with different site coordinates and hence different vertex labels.
    std::vector<Site> best;
    std::vector<Site> img(sites.size());
    for (auto &m : L.pg) {
        for (size_t i = 0; i < sites.size(); i++) img[i] = apply_m(m, sites[i]);
        Site o = *std::min_element(img.begin(), img.end());
        for (auto &s : img) { s[0] -= o[0]; s[1] -= o[1]; }
        std::sort(img.begin(), img.end());
        if (best.empty() || img < best) best = img;
    }
    std::string key(2 * best.size(), '\0');
    for (size_t i = 0; i < best.size(); i++) {
        key[2 * i] = char(int8_t(best[i][0]));
        key[2 * i + 1] = char(int8_t(best[i][1]));
    }
    return key;
}

static std::vector<Site> unpack_sites(const std::string &k) {
    std::vector<Site> out(k.size() / 2);
    for (size_t i = 0; i < out.size(); i++)
        out[i] = {int(int8_t(k[2 * i])), int(int8_t(k[2 * i + 1]))};
    return out;
}

// Number of distinct translation-classes in the point-group orbit.
static int site_orbit_size(const Lattice &L, const std::vector<Site> &sites) {
    std::unordered_set<std::string> forms;
    std::vector<Site> img(sites.size());
    for (auto &m : L.pg) {
        for (size_t i = 0; i < sites.size(); i++) img[i] = apply_m(m, sites[i]);
        Site o = *std::min_element(img.begin(), img.end());
        for (auto &s : img) { s[0] -= o[0]; s[1] -= o[1]; }
        std::sort(img.begin(), img.end());
        std::string key(2 * img.size(), '\0');
        for (size_t i = 0; i < img.size(); i++) {
            key[2 * i] = char(int8_t(img[i][0]));
            key[2 * i + 1] = char(int8_t(img[i][1]));
        }
        forms.insert(key);
    }
    return int(forms.size());
}

static std::vector<std::pair<int, int>> induced_bonds(
        const Lattice &L, const std::vector<Site> &sites) {
    std::unordered_map<int64_t, int> idx;
    for (size_t i = 0; i < sites.size(); i++)
        idx[(int64_t(sites[i][0]) << 32) ^ uint32_t(sites[i][1])] = int(i);
    std::vector<std::pair<int, int>> out;
    for (size_t i = 0; i < sites.size(); i++)
        for (auto &d : L.dirs) {
            int64_t k = (int64_t(sites[i][0] + d[0]) << 32) ^
                        uint32_t(sites[i][1] + d[1]);
            auto it = idx.find(k);
            if (it != idx.end()) {
                int a = int(i), b = it->second;
                out.push_back({std::min(a, b), std::max(a, b)});
            }
        }
    std::sort(out.begin(), out.end());
    return out;
}

// ---------------------------------------------------------------------------
// graph canonical labelling (individualisation-refinement)
// ---------------------------------------------------------------------------

// Certificate: vertex count plus the upper triangle of the relabelled
// adjacency matrix, bit (i,j) in row-major order -- the same sequence
// nlce.core.graphs._certificate produces, packed into words.
struct Cert {
    int n = 0;
    std::array<uint64_t, 2> bits{0, 0};
    bool operator==(const Cert &o) const {
        return n == o.n && bits == o.bits;
    }
    bool operator<(const Cert &o) const {
        if (n != o.n) return n < o.n;
        if (bits[0] != o.bits[0]) return bits[0] < o.bits[0];
        return bits[1] < o.bits[1];
    }
};

struct CertHash {
    size_t operator()(const Cert &c) const {
        return std::hash<uint64_t>()(c.bits[0] * 1000003u ^ c.bits[1] ^
                                     uint64_t(c.n));
    }
};

static void refine(const std::vector<std::vector<int>> &adj,
                   std::vector<int> &colors) {
    int n = int(adj.size());
    std::vector<std::pair<int, std::vector<int>>> sig(n);
    std::vector<std::pair<int, std::vector<int>>> uniq;
    std::vector<int> nc(n);
    while (true) {
        for (int i = 0; i < n; i++) {
            sig[i].first = colors[i];
            sig[i].second.clear();
            for (int j : adj[i]) sig[i].second.push_back(colors[j]);
            std::sort(sig[i].second.begin(), sig[i].second.end());
        }
        uniq = sig;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (int i = 0; i < n; i++)
            nc[i] = int(std::lower_bound(uniq.begin(), uniq.end(), sig[i]) -
                        uniq.begin());
        if (nc == colors) return;
        colors = nc;
    }
}

static Cert certificate(const std::vector<std::vector<int>> &adj,
                        const std::vector<int> &perm, int n) {
    Cert c;
    c.n = n;
    std::vector<std::vector<char>> m(n, std::vector<char>(n, 0));
    for (int i = 0; i < n; i++)
        for (int j : adj[i]) m[perm[i]][perm[j]] = 1;
    int k = 0;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            if (m[i][j]) c.bits[k >> 6] |= uint64_t(1) << (k & 63);
            k++;
        }
    return c;
}

static void canon_rec(const std::vector<std::vector<int>> &adj,
                      std::vector<int> colors, int n,
                      Cert &best, std::vector<int> &best_perm, bool &have) {
    refine(adj, colors);
    std::unordered_map<int, std::vector<int>> cells;
    for (int i = 0; i < n; i++) cells[colors[i]].push_back(i);
    int target = -1;
    std::vector<int> ckeys;
    for (auto &kv : cells) ckeys.push_back(kv.first);
    std::sort(ckeys.begin(), ckeys.end());
    for (int c : ckeys)
        if (cells[c].size() > 1) { target = c; break; }

    if (target < 0) {
        Cert cert = certificate(adj, colors, n);
        if (!have || cert < best) {
            best = cert;
            best_perm = colors;
            have = true;
        }
        return;
    }
    for (int v : cells[target]) {
        std::vector<int> nc = colors;
        for (int i = 0; i < n; i++)
            if (nc[i] > colors[v] || (nc[i] == colors[v] && i != v)) nc[i]++;
        canon_rec(adj, nc, n, best, best_perm, have);
    }
}

// Returns the certificate and perm[v] = canonical index of vertex v.
static Cert canonical(int nverts, const std::vector<std::pair<int, int>> &edges,
                      std::vector<int> &perm) {
    std::vector<std::vector<int>> adj(nverts);
    for (auto &e : edges) {
        adj[e.first].push_back(e.second);
        adj[e.second].push_back(e.first);
    }
    std::vector<int> colors(nverts, 0);
    refine(adj, colors);
    Cert best;
    bool have = false;
    canon_rec(adj, colors, nverts, best, perm, have);
    return best;
}

// ---------------------------------------------------------------------------
// displacements
// ---------------------------------------------------------------------------

struct DispInfo {
    Site canon;
    int orbit;      // disp_orbit_size
    int index;      // dense index of the canonical displacement
};

// canon_disp and disp_orbit_size are pure functions of a small set of
// displacements but the Python build recomputes them per site pair -- 645k
// calls over 165 distinct values at 9 sites -- so they are memoised here.
struct DispCache {
    const Lattice &L;
    std::unordered_map<int64_t, DispInfo> memo;
    // canonical displacement -> dense index.  Kept separately from `memo`,
    // which is keyed by the *queried* displacement: the canonical
    // representative of an orbit is often never queried itself, so looking its
    // index up in `memo` would mint a second index for the same bucket.
    std::unordered_map<int64_t, int> canon_index;
    std::vector<Site> order;

    explicit DispCache(const Lattice &l) : L(l) {}

    static int64_t key(const Site &d) {
        return (int64_t(d[0]) << 32) ^ uint32_t(d[1]);
    }

    const DispInfo &get(const Site &d) {
        int64_t k = key(d);
        auto it = memo.find(k);
        if (it != memo.end()) return it->second;

        Site best = apply_m(L.pg[0], d);
        std::unordered_set<int64_t> forms;
        for (auto &m : L.pg) {
            Site img = apply_m(m, d);
            forms.insert(key(img));
            if (img < best) best = img;
        }
        DispInfo info;
        info.canon = best;
        info.orbit = int(forms.size());
        auto ins = canon_index.emplace(key(best), int(order.size()));
        if (ins.second) order.push_back(best);
        info.index = ins.first->second;
        return memo.emplace(k, info).first->second;
    }
};

// ---------------------------------------------------------------------------
// the build
// ---------------------------------------------------------------------------

struct Result {
    std::vector<size_t> clusters_per_level;
    std::vector<size_t> classes_cumulative;
    size_t accp_entries = 0;
    // per canonical displacement: summed orbit numerators over all (class,a,b)
    std::vector<int64_t> disp_numsum;
    std::vector<int> disp_den;
    double t_enum = 0, t_classify = 0, t_accp = 0;
};

int main(int argc, char **argv) {
    int smax = 10;
    bool do_accp = true;
    bool dump = false;
    bool dump_entries = false;   // every accp entry, for the entry-level check
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--size")) smax = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-accp")) do_accp = false;
        else if (!strcmp(argv[i], "--dump")) dump = true;
        else if (!strcmp(argv[i], "--dump-entries")) { dump = true; dump_entries = true; }
    }

    Lattice L = Lattice::triangular();
    DispCache disp(L);
    Result R;

    std::unordered_map<Cert, uint32_t, CertHash> class_id;
    std::vector<int64_t> class_mult;

    // accp[(disp_index, class_id, a, b)] -> summed orbit numerator.  The
    // denominator is disp_orbit_size, constant inside a displacement bucket,
    // so only the numerator has to be accumulated.
    std::unordered_map<uint64_t, int64_t> accp;

    std::vector<std::string> cur = {canon_sites(L, {{0, 0}})};
    std::vector<Site> nbrs;

    for (int s = 1; s <= smax; s++) {
        R.clusters_per_level.push_back(cur.size());

        double t0 = now();
        // subtract this level's classify and accp time, not the running
        // totals: everything else in the per-cluster loop is enumeration
        // bookkeeping (unpack, induced bonds, orbit size)
        double c0 = R.t_classify, a0 = R.t_accp;
        for (const std::string &pc : cur) {
            std::vector<Site> sites = unpack_sites(pc);
            std::sort(sites.begin(), sites.end());
            auto bonds = induced_bonds(L, sites);
            int orbit = site_orbit_size(L, sites);
            double t1 = now();

            std::vector<int> perm;
            Cert cert = canonical(int(sites.size()), bonds, perm);
            auto ins = class_id.emplace(cert, uint32_t(class_id.size()));
            uint32_t cid = ins.first->second;
            if (ins.second) class_mult.push_back(0);
            class_mult[cid] += orbit;
            R.t_classify += now() - t1;

            if (do_accp) {
                t1 = now();
                int n = int(sites.size());
                for (int u = 0; u < n; u++) {
                    int mu = perm[u];
                    for (int w = 0; w < n; w++) {
                        Site d = {sites[w][0] - sites[u][0],
                                  sites[w][1] - sites[u][1]};
                        const DispInfo &di = disp.get(d);
                        uint64_t k = (uint64_t(di.index) << 44) |
                                     (uint64_t(cid) << 12) |
                                     (uint64_t(mu) << 6) | uint64_t(perm[w]);
                        accp[k] += orbit;
                    }
                }
                R.t_accp += now() - t1;
            }
        }
        R.t_enum += now() - t0 - (R.t_classify - c0) - (R.t_accp - a0);
        R.classes_cumulative.push_back(class_id.size());

        printf("  sites %-3d clusters %10zu  classes %10zu  "
               "[enum %6.1fs classify %6.1fs accp %6.1fs]\n",
               s, cur.size(), class_id.size(), R.t_enum, R.t_classify,
               R.t_accp);
        fflush(stdout);
        if (s == smax) break;

        // grow one site, dedup on the canonical key
        double t2 = now();
        std::unordered_set<std::string> seen;
        std::vector<std::string> nxt;
        for (const std::string &pc : cur) {
            std::vector<Site> sites = unpack_sites(pc);
            std::unordered_set<int64_t> sset;
            for (auto &u : sites) sset.insert(DispCache::key(u));
            std::vector<Site> cand;
            for (auto &u : sites) {
                L.neighbours(u, nbrs);
                for (auto &w : nbrs)
                    if (!sset.count(DispCache::key(w))) cand.push_back(w);
            }
            std::sort(cand.begin(), cand.end());
            cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
            for (auto &w : cand) {
                std::vector<Site> ext = sites;
                ext.push_back(w);
                std::string ck = canon_sites(L, ext);
                if (seen.insert(ck).second) nxt.push_back(ck);
            }
        }
        cur.swap(nxt);
        R.t_enum += now() - t2;
    }

    R.accp_entries = accp.size();
    printf("\nclasses %zu   accp entries %zu\n", class_id.size(),
           R.accp_entries);
    printf("enumerate %.2fs   classify %.2fs   accp %.2fs   total %.2fs\n",
           R.t_enum, R.t_classify, R.t_accp,
           R.t_enum + R.t_classify + R.t_accp);

    if (dump) {
        // Per-displacement checksums the Python build can reproduce: entry
        // count and summed weight numerator, with the shared denominator.
        std::unordered_map<uint32_t, std::pair<size_t, int64_t>> per;
        for (auto &kv : accp) {
            uint32_t di = uint32_t(kv.first >> 44);
            per[di].first++;
            per[di].second += kv.second;
        }
        printf("CHECK classes %zu accp_entries %zu\n", class_id.size(),
               R.accp_entries);
        if (dump_entries) {
            std::vector<Cert> by_id(class_id.size());
            for (auto &kv : class_id) by_id[kv.second] = kv.first;
            for (auto &kv : accp) {
                uint32_t di = uint32_t(kv.first >> 44);
                uint32_t cid = uint32_t((kv.first >> 12) & 0xffffffffu);
                int a = int((kv.first >> 6) & 63), b = int(kv.first & 63);
                Site c = disp.order[di];
                printf("E %d %d %d %llu %llu %d %d %lld\n", c[0], c[1],
                       by_id[cid].n, (unsigned long long)by_id[cid].bits[0],
                       (unsigned long long)by_id[cid].bits[1], a, b,
                       (long long)kv.second);
            }
        }
        std::vector<uint32_t> ks;
        for (auto &kv : per) ks.push_back(kv.first);
        std::sort(ks.begin(), ks.end());
        for (uint32_t di : ks) {
            Site c = disp.order[di];
            printf("DISP %d %d %zu %lld\n", c[0], c[1], per[di].first,
                   (long long)per[di].second);
        }
    }
    return 0;
}
