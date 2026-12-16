#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {
inline void add_sample(std::uint16_t value, int sign, int max_dn,
                       int& n, std::int64_t& s, std::int64_t& ss) {
    if (value > 0 && value < max_dn) {
        n += sign;
        s += sign * static_cast<int>(value);
        ss += sign * static_cast<std::int64_t>(value) * value;
    }
}

void band(const std::uint16_t* raw, int h, int w, int factor, int max_dn,
          double minimum_mean, int first_out, int last_out, float* out) {
    // At 12 bits, seven-pixel horizontal and 49-pixel vertical squared sums
    // fit uint32 exactly. Multiplication in the final expression uses double.
    std::vector<std::uint32_t> hs(7*w,0), hss(7*w,0), vs(w,0), vss(w,0);
    std::vector<std::uint8_t> hn(7*w,0);
    std::vector<int> vn(w,0), accepted(w/factor,0);
    std::vector<double> total(w/factor,0.);
    const int first_raw = std::max(0, first_out*factor-3);
    const int last_raw = std::min(h, last_out*factor+3);
    const int ow = w/factor;
    const int minimum_valid = static_cast<int>(std::ceil(.8*factor*factor));
    for (int y=first_raw; y<last_raw; ++y) {
        const auto* row = raw+static_cast<std::int64_t>(y)*w;
        const int slot = (y-first_raw)%7;
        int n=0; std::int64_t s=0, ss=0;
        for (int j=0; j<7; ++j) add_sample(row[j],1,max_dn,n,s,ss);
        for (int x=3; x<w-3; ++x) {
            if (x>3) {
                add_sample(row[x-4],-1,max_dn,n,s,ss);
                add_sample(row[x+3],1,max_dn,n,s,ss);
            }
            const int p=slot*w+x;
            vn[x] += n-hn[p];
            vs[x] = vs[x]-hs[p]+static_cast<std::uint32_t>(s);
            vss[x] = vss[x]-hss[p]+static_cast<std::uint32_t>(ss);
            hn[p]=n; hs[p]=s; hss[p]=ss;
        }
        if (y-first_raw<6) continue;
        const int cy=y-3, oy=cy/factor;
        if (oy<first_out || oy>=last_out) continue;
        if (cy>=4 && cy<h-4) {
            const auto* centre=raw+static_cast<std::int64_t>(cy)*w;
            for (int x=4; x<w-4; ++x) {
                const double sum=vs[x]; const int count=vn[x];
                if (!centre[x] || centre[x]>=max_dn || count<40 || sum<=minimum_mean*count) continue;
                const double numerator=std::fmax(static_cast<double>(count)*vss[x]-sum*sum,0.);
                total[x/factor] += std::sqrt(numerator)/(sum+1e-8*count);
                ++accepted[x/factor];
            }
        }
        if ((cy+1)%factor==0) {
            for (int ox=0; ox<ow; ++ox) {
                if (accepted[ox]>=minimum_valid)
                    out[oy*ow+ox]=static_cast<float>(total[ox]/accepted[ox]);
                total[ox]=0.; accepted[ox]=0;
            }
        }
    }
}
} // namespace

extern "C" int lsci_compute(const std::uint16_t* raw, int h, int w, int factor,
                            int max_dn, double minimum_mean, int threads, float* out) noexcept {
    if (!raw || !out || h<8 || w<8 || (factor!=1 && factor!=2 && factor!=4)
        || h%factor || w%factor || max_dn<2 || max_dn>4095 || threads<1
        || !std::isfinite(minimum_mean) || minimum_mean<0 || minimum_mean>=max_dn)
        return 1;
    try {
        const int oh=h/factor;
        std::fill(out,out+static_cast<std::int64_t>(oh)*(w/factor),std::numeric_limits<float>::quiet_NaN());
        threads=std::min(threads,oh);
        std::vector<std::thread> workers;
        // Join any already-started workers even if a later thread cannot start.
        try {
            for (int i=0; i<threads; ++i)
                workers.emplace_back(band,raw,h,w,factor,max_dn,minimum_mean,i*oh/threads,(i+1)*oh/threads,out);
        } catch (...) {
            for (auto& worker:workers) if (worker.joinable()) worker.join();
            return 2;
        }
        for (auto& worker:workers) worker.join();
        return 0;
    } catch (...) {
        return 3;
    }
}
