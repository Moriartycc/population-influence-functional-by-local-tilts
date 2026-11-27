// Paired nonparametric bootstrap for fixed population-mass grids and empirical ranks.
// Arguments: grid specification from asymmetric_design.py, summary.csv, cloud.csv.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "empirical_intervals.h"

using Pair = std::array<double, 2>;
enum Method { knots, mesh2, mesh1, ranks, methods };
using Estimates = std::array<Pair, methods>;
using Counts = std::array<int, methods>;
enum class MassRule { grids, resample, original };
MassRule mass_rule = MassRule::grids;
#ifndef FINE_BINS
#define FINE_BINS 100
#endif
constexpr int trials = 500, workers = 6, fine_bins = FINE_BINS;
static_assert(fine_bins % 2 == 0);

struct Budget {
    double gamma;
    Pair truth;
    std::vector<std::array<int, 2>> single;
    std::vector<std::array<int, 4>> two;
};
struct Design {
    double kappa;
    std::vector<double> endpoints;
    std::vector<Budget> budgets;
    explicit Design(const char* path) {
        std::ifstream in(path);
        int nknots, ngrid;
        if (!(in >> kappa >> nknots >> ngrid) || nknots < 2 || ngrid < 2)
            throw std::runtime_error("Invalid grid header");
        endpoints.resize(nknots);
        for (auto& v : endpoints) in >> v;
        budgets.resize(ngrid);
        for (auto& b : budgets) {
            int a, d;
            in >> b.gamma >> b.truth[0] >> b.truth[1] >> a >> d;
            b.single.resize(a); b.two.resize(d);
            for (auto& ij : b.single) in >> ij[0] >> ij[1];
            for (auto& ijkl : b.two) in >> ijkl[0] >> ijkl[1] >> ijkl[2] >> ijkl[3];
        }
        if (!in) throw std::runtime_error("Invalid grid file");
    }
};

// Maximize over all runs of at most L consecutive bins, and all unions of
// at most two runs using at most L bins in total, for every capacity L.
template<int bins>
std::array<Pair,bins+1> grid_maxima(const std::array<double,bins>& score) {
    struct Row {
        std::array<double,bins+1> end1{}, best1{}, end2{}, best2{};
    };
    Row previous, current;
    Row* old = &previous;
    Row* next = &current;
    // Centered squared responses have a central block of nonpositive cells.
    // An interval crossing that block leaves only nonnegative cells outside,
    // so even with a second interval its total score is at most zero.
    int first_negative=0, last_negative=bins-1;
    while(first_negative<bins && score[first_negative]>=0) ++first_negative;
    while(last_negative>=0 && score[last_negative]>=0) --last_negative;
    const bool skip=first_negative<=last_negative &&
        std::none_of(score.begin()+first_negative, score.begin()+last_negative+1,
                     [](double x){return x>0;});
    const int capacity=skip ? bins-(last_negative-first_negative+1) : bins;
    for (int j=0; j<bins; ++j) {
        if(skip && j==first_negative) {
            old->end1.fill(0); old->end2.fill(0);
            j=last_negative;
            continue;
        }
        const double cell=score[j];
        for (int cap=1; cap<=capacity; ++cap) {
            next->end1[cap] = std::max(0.,old->end1[cap-1]) + cell;
            next->best1[cap] = std::max(old->best1[cap], next->end1[cap]);
            next->end2[cap] = std::max(old->best1[cap-1],old->end2[cap-1]) + cell;
            next->best2[cap] = std::max(old->best2[cap], next->end2[cap]);
        }
        std::swap(old,next);
    }
    std::array<Pair,bins+1> best;
    for (int c=0;c<=bins;++c) {
        const int used=std::min(c,capacity);
        best[c]={old->best1[used],old->best2[used]};
    }
    return best;
}

struct Sample {
    const Design& design;
    const int n;
    std::vector<double> y;
    std::vector<int> fine_bin, special_bin, left, right, largest, count;
    std::vector<double> sums, cumulative;
    std::vector<int> totals;
    EmpiricalIntervals empirical;
    Sample(const Design& design, const std::vector<double>& w)
        : design(design), n(static_cast<int>(w.size())), y(n), fine_bin(n), special_bin(n),
          left(n), right(n), largest(n), count(n,1), sums(design.endpoints.size()),
          cumulative(design.endpoints.size()), totals(design.endpoints.size()),
          empirical(mass_rule == MassRule::grids ? 0 : n) {
        const double k2=design.kappa*design.kappa;
        for (int i=0;i<n;++i) {
            y[i]=std::abs(w[i]);
            fine_bin[i]=std::clamp(int(fine_bins*(w[i]+k2)/(1+k2)),0,fine_bins-1);
            auto end=std::lower_bound(design.endpoints.begin()+1,design.endpoints.end(),w[i]);
            special_bin[i]=int(std::min(end,design.endpoints.end()-1)-design.endpoints.begin());
            left[i]=i; right[i]=n-1-i; largest[i]=i;
        }
        std::sort(largest.begin(),largest.end(),[&](int a,int b){return y[a]>y[b];});
    }

    std::vector<double> rank_curve(const std::vector<int>& order, double mean,
                                   const std::vector<int>& limits) const {
        std::vector<double> curve;
        int consumed=0, cursor=0, partial=0;
        double value=0;
        for (int limit : limits) {
            while (consumed<limit && cursor<n && y[order[cursor]]>mean) {
                const int i=order[cursor], add=std::min(limit-consumed,count[i]-partial);
                value += add*(y[i]-mean);
                consumed += add; partial += add;
                if (partial==count[i]) {++cursor; partial=0;}
            }
            curve.push_back(value/n);
        }
        return curve;
    }

    std::vector<Estimates> evaluate(const std::vector<Budget>& budgets) {
        if (mass_rule != MassRule::grids) {
            const auto pairs = empirical.maxima(y,count,budgets,mass_rule == MassRule::original);
            std::vector<Estimates> result(budgets.size());
            for (size_t g=0; g<budgets.size(); ++g) result[g][0] = pairs[g];
            return result;
        }
        std::fill(sums.begin(),sums.end(),0.);
        std::fill(totals.begin(),totals.end(),0);
        std::array<double,fine_bins> fine{};
        std::array<int,fine_bins> freq{};
        double total=0;
        for (int i=0;i<n;++i) {
            const double weighted=count[i]*y[i];
            total+=weighted;
            fine[fine_bin[i]]+=weighted; freq[fine_bin[i]]+=count[i];
            sums[special_bin[i]]+=weighted; totals[special_bin[i]]+=count[i];
        }
        const double mean=total/n;
        for (size_t j=1;j<sums.size();++j)
            cumulative[j]=cumulative[j-1]+(sums[j]-mean*totals[j])/n;
        for (int j=0;j<fine_bins;++j) fine[j]=(fine[j]-mean*freq[j])/n;
        std::array<double,fine_bins/2> coarse{};
        for (int j=0;j<fine_bins/2;++j) coarse[j]=fine[2*j]+fine[2*j+1];
        auto fine_best=grid_maxima<fine_bins>(fine);
        auto coarse_best=grid_maxima<fine_bins/2>(coarse);
        std::vector<int> limits;
        for (const auto& b : budgets) limits.push_back(int(std::floor(n*b.gamma+1e-10)));
        auto l=rank_curve(left,mean,limits), r=rank_curve(right,mean,limits);
        auto top=rank_curve(largest,mean,limits);
        std::vector<Estimates> result(budgets.size());
        for (size_t g=0;g<budgets.size();++g) {
            const auto& b=budgets[g];
            double one=0;
            for (auto ij:b.single) one=std::max(one,cumulative[ij[1]]-cumulative[ij[0]]);
            double two=one;
            for (auto q:b.two) two=std::max(two,(cumulative[q[1]]-cumulative[q[0]])
                                                  +(cumulative[q[3]]-cumulative[q[2]]));
            result[g][knots]={one,two};
            const auto& c=coarse_best[int(std::floor(fine_bins/2*b.gamma+1e-12))];
            const auto& f=fine_best[int(std::floor(fine_bins*b.gamma+1e-12))];
            result[g][mesh2]={std::max(one,c[0]),std::max(two,c[1])};
            result[g][mesh1]={std::max(one,f[0]),std::max(two,f[1])};
            result[g][ranks]={std::max(l[g],r[g]),top[g]};
        }
        return result;
    }
};

double distance(Pair a,Pair b) {return std::hypot(a[0]-b[0],a[1]-b[1]);}
double quantile90(std::vector<double>& values) {
    std::sort(values.begin(),values.end());
    const double idx=.90*(values.size()-1);
    const size_t k=static_cast<size_t>(idx);
    return values[k]+(idx-k)*(values[std::min(k+1,values.size()-1)]-values[k]);
}

void trial(const Design& design,int n,int id,const std::vector<Budget>& budgets,
           std::vector<Counts>& hits,std::ostream* cloud) {
    std::seed_seq seed{20261126u,unsigned(n),unsigned(id)};
    std::mt19937 rng(seed);
    const double k2=design.kappa*design.kappa;
    std::uniform_real_distribution<double> unit(0.,1.);
    std::uniform_int_distribution<int> draw(0,n-1);
    std::vector<double> w(n);
    for (auto& value:w) value=(1+k2)*unit(rng)-k2;
    std::sort(w.begin(),w.end());
    Sample sample(design,w);
    const auto observed=sample.evaluate(budgets);
    std::vector<std::array<std::vector<double>,methods>> radii(budgets.size());
    const int active = mass_rule == MassRule::grids ? methods : 1;
    for(auto& row:radii) for(auto& v:row) v.reserve(n);
    for(int b=0;b<n;++b) {
        std::fill(sample.count.begin(),sample.count.end(),0);
        for(int j=0;j<n;++j) ++sample.count[draw(rng)];
        const auto boot=sample.evaluate(budgets);
        for(size_t g=0;g<budgets.size();++g) for(int m=0;m<active;++m)
            radii[g][m].push_back(distance(boot[g][m],observed[g][m]));
        if(cloud) {
            *cloud<<b;
            for(int m=0;m<active;++m) *cloud<<','<<observed[0][m][0]<<','<<observed[0][m][1]
                                              <<','<<boot[0][m][0]<<','<<boot[0][m][1];
            *cloud<<'\n';
        }
    }
    for(size_t g=0;g<budgets.size();++g) for(int m=0;m<active;++m)
        hits[g][m]+=distance(budgets[g].truth,observed[g][m])<=quantile90(radii[g][m]);
}

int main(int argc,char** argv) {
    // A cluster task owns one disjoint block of trial IDs at all four n.
    // The Slurm wrapper atomically publishes its CSV after a successful exit.
    if(argc==6 && std::string(argv[1])=="--empirical-block") {
        const int first=std::stoi(argv[4]), size=std::stoi(argv[5]);
        if(first<0 || size<=0 || first>1000000000-size) return 2;
        mass_rule=MassRule::resample;
        Design design(argv[2]);
        auto budgets=design.budgets;
        budgets.pop_back(); // the separate, illustrative bootstrap cloud
        std::ofstream out(argv[3]);
        if(!out) return 1;
        out<<std::setprecision(17)<<"kappa,n,gamma,first_trial,trials,resamples,empirical_hits\n";
        for(int n:{500,1000,1500,2500}) {
            std::vector<Counts> hits(budgets.size());
            for(int id=first; id<first+size; ++id) trial(design,n,id,budgets,hits,nullptr);
            for(size_t g=0; g<budgets.size(); ++g)
                out<<design.kappa<<','<<n<<','<<budgets[g].gamma<<','<<first<<','
                   <<size<<','<<n<<','<<hits[g][0]<<'\n';
            out.flush();
            if(!out) return 1;
        }
        return 0;
    }
    if(argc<4 || argc>5) {std::cerr<<"usage: asymmetric grid.txt summary.csv cloud.csv [resample|original]\n";return 2;}
    if (argc==5) {
        const std::string rule=argv[4];
        if(rule=="resample") mass_rule=MassRule::resample;
        else if(rule=="original") mass_rule=MassRule::original;
        else return 2;
    }
    const bool use_grids = mass_rule == MassRule::grids;
    const std::string method = mass_rule == MassRule::original ? "original" : "empirical";
    Design design(argv[1]);
    auto budgets=design.budgets;
    const std::vector<Budget> example{budgets.back()};
    budgets.pop_back();
    if (std::string(argv[2]) == "--example" && mass_rule == MassRule::resample) {
        std::ofstream cloud(argv[3]);
        if (!cloud) return 1;
        cloud << std::setprecision(17)
              << "resample,empirical_estimate_one,empirical_estimate_two,"
              << "empirical_bootstrap_one,empirical_bootstrap_two\n";
        std::vector<Counts> unused(1);
        trial(design, 2500, trials, example, unused, &cloud);
        return !cloud;
    }
    if(std::string(argv[2])=="--check") {
        std::vector<double> w; std::vector<int> counts; double value; int count;
        while(std::cin>>value>>count){w.push_back(value);counts.push_back(count);}
        if(!std::is_sorted(w.begin(),w.end()) || std::accumulate(counts.begin(),counts.end(),0)!=int(w.size()))
            return 2;
        Sample sample(design,w); sample.count=counts;
        for(const auto& row:sample.evaluate(budgets)) {
            for(auto pair:row) std::cout<<std::setprecision(17)<<pair[0]<<' '<<pair[1]<<' ';
            std::cout<<'\n';
        }
        return 0;
    }
    std::ofstream out(argv[2]),cloud(argv[3]);
    if(!out || !cloud) return 1;
    out<<std::setprecision(17)<<"kappa,n,gamma,trials,resamples,";
    if(use_grids) out<<"knots_hits,bins"<<fine_bins/2<<"_hits,bins"<<fine_bins<<"_hits,rank_hits\n";
    else out<<method<<"_hits\n";
    cloud<<std::setprecision(17)<<"resample";
    const std::vector<std::string> names = use_grids
        ? std::vector<std::string>{"knots","bins"+std::to_string(fine_bins/2),"bins"+std::to_string(fine_bins),"rank"}
        : std::vector<std::string>{method};
    for(const auto& m:names)
        for(const std::string col:{"estimate_one","estimate_two","bootstrap_one","bootstrap_two"})
            cloud<<','<<m<<'_'<<col;
    cloud<<'\n';
    for(int n:{500,1000,1500,2500}) {
        std::array<std::vector<Counts>,workers> counts;
        std::vector<std::thread> threads;
        for(int j=0;j<workers;++j) {
            counts[j].resize(budgets.size());
            threads.emplace_back([&,j](){for(int t=j;t<trials;t+=workers)trial(design,n,t,budgets,counts[j],nullptr);});
        }
        for(auto& th:threads) th.join();
        for(size_t g=0;g<budgets.size();++g) {
            out<<design.kappa<<','<<n<<','<<budgets[g].gamma<<','<<trials<<','<<n;
            for(size_t m=0;m<names.size();++m) {
                int hits=0;for(const auto& block:counts) hits+=block[g][m];
                out<<','<<hits;
            }
            out<<'\n';
        }
        out.flush();
        std::cout<<"Completed n="<<n<<std::endl;
    }
    std::vector<Counts> unused(1);
    trial(design,2500,trials,example,unused,&cloud);
    return !(out&&cloud);
}
