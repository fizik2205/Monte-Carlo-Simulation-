// =============================================================================
// reactor_mc.cpp  --  3D Monte Carlo neutron transport in a cylindrical reactor
//
// Question: how do the probabilities of SCATTERING, ABSORPTION and FISSION
//           influence the lifetime and path length of neutrons?
//
// Model (one-group, monoenergetic, homogeneous medium):
//   * Core: finite cylinder (radius R, height H) centred on the origin,
//           vacuum boundary (a neutron that exits is lost = "leaked").
//   * Free-flight distance  s = -ln(xi) / Sigma_t         (exponential law)
//   * At each collision the reaction is chosen with probabilities
//         P_s = Sigma_s/Sigma_t   (scatter    -> new isotropic direction)
//         P_a = Sigma_a/Sigma_t   (capture    -> history ends)
//         P_f = Sigma_f/Sigma_t   (fission    -> history ends, nu new neutrons)
//     with P_s + P_a + P_f = 1.   (Sigma_a = radiative capture only.)
//   * Lifetime = total path length / neutron speed (thermal, 2200 m/s).
//   * Source neutrons are born uniformly in the core with isotropic direction.
//
// Tallies: path length, lifetime, #scatters, fate fractions, and the
// single-generation multiplication factor  k = (fission neutrons)/(source n).
//
// Output (CSV, written to the output directory):
//   histories_baseline.csv   one row per neutron for the baseline case
//   tracks.csv               collision positions of a few neutrons (3D plot)
//   sweeps.csv               summary statistics for all parameter sweeps
//
// Build:  g++ -O2 -std=c++17 -o reactor_mc reactor_mc.cpp
// Run:    ./reactor_mc [neutrons_per_case=50000] [seed=12345] [outdir=.]
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using Rng = std::mt19937_64;
constexpr double PI = 3.14159265358979323846;
constexpr double INF = std::numeric_limits<double>::infinity();

// ------------------------------- helpers -------------------------------------
inline double uniform01(Rng& g) {          // uniform in (0,1]  (safe for log)
    static std::uniform_real_distribution<double> d(0.0, 1.0);
    return 1.0 - d(g);
}

// ------------------------------- model ---------------------------------------
struct Geometry {
    double R = 50.0;    // cm
    double H = 100.0;   // cm
};

struct Material {
    double sigma_t = 0.5;   // total macroscopic cross section [1/cm]
    double p_s = 0.8;       // scattering probability per collision
    double p_a = 0.1;       // absorption (capture) probability
    double p_f = 0.1;       // fission probability
    double nu = 2.43;       // mean neutrons per fission
    double speed = 2.2e5;   // cm/s  (2200 m/s thermal neutron)
};

enum class Fate { Absorbed, Fission, Leaked };

const char* fate_name(Fate f) {
    switch (f) {
        case Fate::Absorbed: return "absorbed";
        case Fate::Fission:  return "fission";
        default:             return "leaked";
    }
}

struct History {
    Fate fate;
    double path;        // total path length [cm]
    int n_scatter;      // number of scattering collisions
    int n_fission_n;    // neutrons released if fission (0 otherwise)
};

// Distance from (x,y,z) along (ux,uy,uz) to the cylinder surface (inside point)
double distance_to_boundary(const Geometry& g, double x, double y, double z,
                            double ux, double uy, double uz) {
    double dz = INF;
    if (uz > 0.0)      dz = (0.5 * g.H - z) / uz;
    else if (uz < 0.0) dz = (-0.5 * g.H - z) / uz;

    double dr = INF;
    double a = ux * ux + uy * uy;
    if (a > 1e-15) {
        double b = x * ux + y * uy;
        double c = x * x + y * y - g.R * g.R;          // <= 0 inside
        double disc = std::max(0.0, b * b - a * c);
        dr = (-b + std::sqrt(disc)) / a;               // positive root
    }
    return std::max(0.0, std::min(dz, dr));
}

void isotropic(Rng& g, double& ux, double& uy, double& uz) {
    double mu = 2.0 * uniform01(g) - 1.0;
    double phi = 2.0 * PI * uniform01(g);
    double s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    ux = s * std::cos(phi);
    uy = s * std::sin(phi);
    uz = mu;
}

// Track one neutron from birth to death.  If `trk` is non-null, write the
// position at birth and after every collision / boundary crossing.
History track_neutron(const Material& m, const Geometry& geo, Rng& g,
                      std::ofstream* trk = nullptr, int id = 0) {
    // birth: uniform in cylinder
    double r = geo.R * std::sqrt(uniform01(g));
    double th = 2.0 * PI * uniform01(g);
    double x = r * std::cos(th), y = r * std::sin(th);
    double z = (uniform01(g) - 0.5) * geo.H;
    double ux, uy, uz;
    isotropic(g, ux, uy, uz);

    History h{Fate::Leaked, 0.0, 0, 0};
    int step = 0;
    const int MAX_STEPS = 2000000;
    auto log_pos = [&]() {
        if (trk && step <= 400)
            *trk << id << ',' << step << ',' << x << ',' << y << ',' << z << '\n';
    };
    log_pos();

    while (step < MAX_STEPS) {
        double s = -std::log(uniform01(g)) / m.sigma_t;      // free flight
        double db = distance_to_boundary(geo, x, y, z, ux, uy, uz);

        if (s >= db) {                                        // leaves the core
            h.path += db;
            x += db * ux; y += db * uy; z += db * uz;
            ++step; log_pos();
            h.fate = Fate::Leaked;
            return h;
        }

        h.path += s;
        x += s * ux; y += s * uy; z += s * uz;
        ++step; log_pos();

        double xi = uniform01(g);                             // reaction type
        if (xi < m.p_s) {
            ++h.n_scatter;
            isotropic(g, ux, uy, uz);
        } else if (xi < m.p_s + m.p_a) {
            h.fate = Fate::Absorbed;
            return h;
        } else {
            h.fate = Fate::Fission;
            int base = static_cast<int>(std::floor(m.nu));
            h.n_fission_n = base + (uniform01(g) < (m.nu - base) ? 1 : 0);
            return h;
        }
    }
    return h;   // safety cap (never reached for physical parameters)
}

// ------------------------------- statistics ----------------------------------
struct Summary {
    long n = 0;
    double mean_path = 0, se_path = 0;
    double mean_time = 0, se_time = 0;
    double mean_scat = 0;
    double f_abs = 0, f_fis = 0, f_leak = 0;
    double k = 0, se_k = 0;
};

Summary run_batch(const Material& m, const Geometry& geo, long N, Rng& g,
                  std::ofstream* hist = nullptr, std::ofstream* trk = nullptr,
                  int n_tracks = 0) {
    double sp = 0, sp2 = 0, ss = 0, sk = 0, sk2 = 0;
    long na = 0, nf = 0, nl = 0;
    for (long i = 0; i < N; ++i) {
        History h = track_neutron(m, geo, g, (trk && i < n_tracks) ? trk : nullptr,
                                  static_cast<int>(i));
        sp += h.path;  sp2 += h.path * h.path;
        ss += h.n_scatter;
        sk += h.n_fission_n;  sk2 += double(h.n_fission_n) * h.n_fission_n;
        if (h.fate == Fate::Absorbed) ++na;
        else if (h.fate == Fate::Fission) ++nf;
        else ++nl;
        if (hist)
            *hist << i << ',' << fate_name(h.fate) << ',' << h.path << ','
                  << h.path / m.speed << ',' << h.n_scatter << '\n';
    }
    Summary s;
    s.n = N;
    s.mean_path = sp / N;
    s.se_path = std::sqrt(std::max(0.0, sp2 / N - s.mean_path * s.mean_path) / N);
    s.mean_time = s.mean_path / m.speed;
    s.se_time = s.se_path / m.speed;
    s.mean_scat = ss / N;
    s.f_abs = double(na) / N;
    s.f_fis = double(nf) / N;
    s.f_leak = double(nl) / N;
    s.k = sk / N;
    s.se_k = std::sqrt(std::max(0.0, sk2 / N - s.k * s.k) / N);
    return s;
}

// ------------------------------- output --------------------------------------
void write_header(std::ofstream& f) {
    f << "sweep,sigma_t,p_s,p_a,p_f,nu,n,mean_path_cm,se_path_cm,mean_lifetime_s,"
         "se_lifetime_s,mean_scatters,frac_absorbed,frac_fission,frac_leaked,"
         "k_eff,se_k_eff,theory_path_inf_cm,theory_lifetime_inf_s\n";
}

void write_row(std::ofstream& f, const std::string& name, const Material& m,
               const Summary& s) {
    // Infinite-medium theory: number of collisions ~ geometric with success
    // probability q = p_a + p_f  ->  mean path = 1 / (sigma_t * q)
    double q = m.p_a + m.p_f;
    double th_path = (q > 0) ? 1.0 / (m.sigma_t * q) : INF;
    f << std::setprecision(8) << name << ',' << m.sigma_t << ',' << m.p_s << ','
      << m.p_a << ',' << m.p_f << ',' << m.nu << ',' << s.n << ',' << s.mean_path
      << ',' << s.se_path << ',' << s.mean_time << ',' << s.se_time << ','
      << s.mean_scat << ',' << s.f_abs << ',' << s.f_fis << ',' << s.f_leak << ','
      << s.k << ',' << s.se_k << ',' << th_path << ',' << th_path / m.speed << '\n';
}

Material make_material(double p_a, double p_f, double sigma_t = 0.5,
                       double nu = 2.43) {
    Material m;
    m.sigma_t = sigma_t;
    m.p_a = p_a;
    m.p_f = p_f;
    m.p_s = 1.0 - p_a - p_f;
    m.nu = nu;
    return m;
}

std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> v(n);
    for (int i = 0; i < n; ++i) v[i] = a + (b - a) * i / (n - 1);
    return v;
}

// ------------------------------- main ----------------------------------------
int main(int argc, char** argv) {
    long N = (argc > 1) ? std::atol(argv[1]) : 50000;
    unsigned long long seed = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 12345ULL;
    std::string out = (argc > 3) ? argv[3] : ".";
    Geometry geo;
    Rng rng(seed);

    std::cout << "Monte Carlo reactor simulation: " << N << " neutrons/case, seed "
              << seed << "\nCylinder R=" << geo.R << " cm, H=" << geo.H << " cm\n";

    std::ofstream sweeps(out + "/sweeps.csv");
    write_header(sweeps);

    // ---- 1) Baseline case with full per-neutron histories + 3D tracks --------
    {
        Material m = make_material(0.10, 0.10);   // P_s=0.8, P_a=0.1, P_f=0.1
        std::ofstream hist(out + "/histories_baseline.csv");
        std::ofstream trk(out + "/tracks.csv");
        hist << "id,fate,path_cm,lifetime_s,n_scatter\n";
        trk << "id,step,x,y,z\n";
        hist << std::setprecision(8);
        trk << std::setprecision(6);
        Summary s = run_batch(m, geo, N, rng, &hist, &trk, 25);
        write_row(sweeps, "baseline", m, s);
        std::cout << "\nBaseline (P_s=0.8, P_a=0.1, P_f=0.1):\n"
                  << "  mean path     = " << s.mean_path << " +- " << s.se_path << " cm\n"
                  << "  mean lifetime = " << s.mean_time << " s\n"
                  << "  fate: absorbed " << s.f_abs << ", fission " << s.f_fis
                  << ", leaked " << s.f_leak << "\n"
                  << "  k (1 generation) = " << s.k << " +- " << s.se_k << "\n";
    }

    // ---- 2) Sweep absorption probability (P_f fixed = 0.10) ------------------
    for (double pa : linspace(0.02, 0.60, 15)) {
        Material m = make_material(pa, 0.10);
        write_row(sweeps, "absorption", m, run_batch(m, geo, N, rng));
    }
    std::cout << "Absorption sweep done.\n";

    // ---- 3) Sweep fission probability (P_a fixed = 0.10) ---------------------
    for (double pf : linspace(0.0, 0.40, 13)) {
        Material m = make_material(0.10, pf);
        write_row(sweeps, "fission", m, run_batch(m, geo, N, rng));
    }
    std::cout << "Fission sweep done.\n";

    // ---- 4) Sweep scattering probability (P_a = P_f = (1-P_s)/2) -------------
    for (double ps : linspace(0.20, 0.98, 16)) {
        double q = (1.0 - ps) / 2.0;
        Material m = make_material(q, q);
        write_row(sweeps, "scattering", m, run_batch(m, geo, N, rng));
    }
    std::cout << "Scattering sweep done.\n";

    // ---- 5) 2D grid over (P_a, P_f) -------------------------------------------
    long Ngrid = std::max(5000L, N / 4);
    for (double pa : linspace(0.02, 0.50, 13)) {
        for (double pf : linspace(0.02, 0.50, 13)) {
            if (pa + pf > 0.98) continue;                    // keep P_s >= 0.02
            Material m = make_material(pa, pf);
            write_row(sweeps, "grid", m, run_batch(m, geo, Ngrid, rng));
        }
    }
    std::cout << "2D grid done.\nResults written to '" << out << "'.\n";
    return 0;
}