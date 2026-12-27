#include <algorithm>
#include <cmath>
#include <cstdint>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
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

struct Workspace {
    int h,w,factor,max_dn,first_out,last_out;
    double minimum_mean;
    // At 12 bits, seven-pixel horizontal and 49-pixel vertical squared sums
    // fit uint32 exactly. Multiplication in the final expression uses double.
    std::vector<std::uint32_t> hs,hss,vs,vss;
    std::vector<std::uint8_t> hn;
    std::vector<int> vn,accepted;
    std::vector<double> total;
    Workspace(int height,int width,int reduction,int maximum,double floor,int begin,int end)
        : h(height),w(width),factor(reduction),max_dn(maximum),first_out(begin),last_out(end),
          minimum_mean(floor),hs(7*w),hss(7*w),vs(w),vss(w),hn(7*w),vn(w),
          accepted(w/factor),total(w/factor) {}
    void run(const std::uint16_t* raw,float* out) {
    std::fill(hs.begin(),hs.end(),0); std::fill(hss.begin(),hss.end(),0);
    std::fill(vs.begin(),vs.end(),0); std::fill(vss.begin(),vss.end(),0);
    std::fill(hn.begin(),hn.end(),0); std::fill(vn.begin(),vn.end(),0);
    std::fill(accepted.begin(),accepted.end(),0); std::fill(total.begin(),total.end(),0.);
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
};

void band(const std::uint16_t* raw,int h,int w,int factor,int max_dn,double floor,
          int begin,int end,float* out) {
    Workspace workspace(h,w,factor,max_dn,floor,begin,end);
    workspace.run(raw,out);
}

bool valid_arguments(int h,int w,int factor,int max_dn,double floor,int threads) {
    return h>=8 && w>=8 && (factor==1 || factor==2 || factor==4) && h%factor==0 && w%factor==0
        && max_dn>=2 && max_dn<=4095 && threads>=1 && threads<=4
        && std::isfinite(floor) && floor>=0 && floor<max_dn;
}

// One context owns reusable scratch arrays and persistent workers. A single
// caller dispatches one frame at a time; workers never retain previous K data.
class Context {
    int h,w,factor;
    std::vector<std::unique_ptr<Workspace>> spaces;
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable work,done;
    bool stopping=false;
    std::uint64_t generation=0;
    int pending=0,error=0;
    const std::uint16_t* input=nullptr;
    float* output=nullptr;

    void worker(std::size_t index) {
        std::uint64_t seen=0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            work.wait(lock,[&]{return stopping || generation!=seen;});
            if (stopping) return;
            seen=generation;
            const auto* raw=input; auto* out=output;
            lock.unlock();
            int failed=0;
            try { spaces[index]->run(raw,out); } catch (...) { failed=3; }
            lock.lock();
            if (failed) error=failed;
            if (--pending==0) done.notify_one();
        }
    }
    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); stopping=true; }
        work.notify_all();
        for (auto& thread:workers) if (thread.joinable()) thread.join();
    }
public:
    Context(int height,int width,int reduction,int maximum,double floor,int threads)
        : h(height),w(width),factor(reduction) {
        threads=std::min(threads,h/factor);
        for (int i=0;i<threads;++i)
            spaces.emplace_back(new Workspace(h,w,factor,maximum,floor,i*(h/factor)/threads,(i+1)*(h/factor)/threads));
        if (threads==1) return;
        workers.reserve(threads);
        try { for (int i=0;i<threads;++i) workers.emplace_back(&Context::worker,this,i); }
        catch (...) { stop(); throw; }
    }
    ~Context() { stop(); }
    int process(const std::uint16_t* raw,float* out) {
        if (!raw || !out) return 1;
        std::fill(out,out+static_cast<std::int64_t>(h/factor)*(w/factor),std::numeric_limits<float>::quiet_NaN());
        if (workers.empty()) { spaces[0]->run(raw,out); return 0; }
        std::unique_lock<std::mutex> lock(mutex);
        if (stopping || pending) return 2;
        input=raw;output=out;error=0;pending=workers.size();++generation;
        work.notify_all();
        done.wait(lock,[&]{return pending==0;});
        return error;
    }
};
} // namespace

extern "C" void* lsci_create(int h,int w,int factor,int max_dn,double floor,int threads) noexcept {
    if (!valid_arguments(h,w,factor,max_dn,floor,threads)) return nullptr;
    try { return new Context(h,w,factor,max_dn,floor,threads); } catch (...) { return nullptr; }
}

extern "C" int lsci_process(void* context,const std::uint16_t* raw,float* out) noexcept {
    if (!context) return 1;
    try { return static_cast<Context*>(context)->process(raw,out); } catch (...) { return 3; }
}

extern "C" void lsci_destroy(void* context) noexcept { delete static_cast<Context*>(context); }

extern "C" int lsci_compute(const std::uint16_t* raw, int h, int w, int factor,
                            int max_dn, double minimum_mean, int threads, float* out) noexcept {
    if (!raw || !out || !valid_arguments(h,w,factor,max_dn,minimum_mean,threads))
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
