/* Copyright (c) 2016–2026, Adrian Dusa. See LICENSE. */
#ifndef CCUBES_LUT_POLARITY_HPP
#define CCUBES_LUT_POLARITY_HPP

#include "lut_cover.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace lut {
namespace polarity_detail {
using std::vector;
using Row = vector<int>;

// Propose directions by ridge logistic regression on distinct care points.
// A fit is never a certificate. A failed solve leaves pricing unrestricted.
inline vector<double> fit(const vector<Row> &rows, int positives, int n) {
    const double ridge=1e-5;
    const int m=n+1; // the last index is an unpenalized intercept
    vector<double> w(m), trial(m), step(m), h(m*m);
    auto value=[](const Row &row,const vector<double> &weights) {
        double z=0;
        for (int i:row) z+=weights[i];
        return z;
    };
    auto loss=[&](const vector<double> &weights) {
        double total=0;
        for (int i=0;i<n;++i) total+=0.5*ridge*weights[i]*weights[i];
        for (size_t r=0;r<rows.size();++r) {
            double z=value(rows[r],weights)*(r<size_t(positives) ? -1 : 1);
            total+=std::max(0.,z)+std::log1p(std::exp(-std::abs(z)));
        }
        return total;
    };
    for (int iteration=0;iteration<100;++iteration) {
        std::fill(h.begin(),h.end(),0.);
        std::fill(step.begin(),step.end(),0.);
        for (int i=0;i<n;++i) {
            h[i*m+i]=ridge;
            step[i]=-ridge*w[i];
        }
        for (size_t r=0;r<rows.size();++r) {
            const auto &row=rows[r];
            double z=value(row,w), e=std::exp(-std::abs(z));
            double probability=(z<0 ? e : 1.)/(1.+e);
            double gradient=double(r<size_t(positives))-probability;
            double curvature=probability*(1.-probability);
            for (int i:row) {
                step[i]+=gradient;
                for (int j:row) {
                    if (j>i) break;
                    h[i*m+j]+=curvature;
                }
            }
        }
        // Cholesky factorization of the positive definite Hessian.
        for (int i=0;i<m;++i) {
            for (int j=0;j<=i;++j) {
                double &v=h[i*m+j];
                for (int k=0;k<j;++k) v-=h[i*m+k]*h[j*m+k];
                if (i==j) {
                    if (!(v>0)) return {};
                    v=std::sqrt(v);
                } else {
                    v/=h[j*m+j];
                    step[i]-=v*step[j];
                }
            }
            step[i]/=h[i*m+i];
        }
        double norm=0;
        for (int i=n;i>=0;--i) {
            for (int j=i+1;j<m;++j) step[i]-=h[j*m+i]*step[j];
            step[i]/=h[i*m+i];
            if (!std::isfinite(step[i])) return {};
            norm=std::max(norm,std::abs(step[i]));
        }
        double start=loss(w), scale=1.;
        for (;;) {
            for (int i=0;i<m;++i) trial[i]=w[i]+scale*step[i];
            if (norm*scale<1e-8 || loss(trial)<=start) break;
            scale*=0.5;
        }
        w.swap(trial);
        if (norm*scale<1e-8) break;
    }
    return w;
}
} // namespace polarity_detail

// For every ON point its preferred literals must jointly exclude every
// OFF point. The union of these products is then a unate completion.
// A failed check says nothing about other possible orientations.
inline std::vector<unsigned char> certified_polarity(const LutCover &p,int width) {
    using namespace polarity_detail;
    if (!p.positives || !p.negatives) return {};
    const size_t count=size_t(p.positives)+p.negatives;
    auto point=[&](size_t r) {
        return r<size_t(p.positives) ? p.on+r*width : p.off+(r-p.positives)*width;
    };
    vector<int> active;
    for (int j=0;j<width;++j) {
        for (size_t r=1;r<count;++r) if (point(r)[j]!=p.on[j]) {
            active.push_back(j);
            break;
        }
    }
    // Bound the dense fit and auxiliary storage on very wide designs.
    if (active.empty() || active.size()>128 ||
        count>(64u<<20)/((active.size()+1)*sizeof(int)+128)) return {};
    int n=int(active.size());
    auto key=[&](const int *row) {
        std::string s(n,'0');
        for (int j=0;j<n;++j) s[j]+=row[active[j]]-1;
        return s;
    };
    vector<unsigned char> signs(width);
    std::unordered_set<std::string> negatives;
    for (int i=0;i<p.negatives;++i) negatives.insert(key(p.off+size_t(i)*width));
    for (int i=0;i<p.positives;++i) {
        auto s=key(point(i));
        // Adjacent opposite labels force a direction for that coordinate.
        for (int j=0;j<n;++j) {
            s[j]^=1;
            if (negatives.count(s)) {
                auto &direction=signs[active[j]];
                int bit=point(i)[active[j]];
                if (direction && direction!=bit) return {};
                direction=bit;
            }
            s[j]^=1;
        }
    }
    if (std::any_of(active.begin(),active.end(),[&](int j){return !signs[j];})) {
        vector<Row> rows(count);
        for (size_t i=0;i<count;++i) {
            for (int j=0;j<n;++j) if (point(i)[active[j]]==2) rows[i].push_back(j);
            rows[i].push_back(n);
        }
        auto weights=fit(rows,p.positives,n);
        if (weights.empty()) return {};
        for (int j=0;j<n;++j) if (!signs[active[j]]) signs[active[j]]=1+(weights[j]>=0);
    }
    size_t words=(size_t(p.negatives)+63)/64;
    vector<uint64_t> off(n*words);
    for (int i=0;i<p.negatives;++i) for (int j=0;j<n;++j)
        if (p.off[size_t(i)*width+active[j]]==signs[active[j]])
            off[j*words+i/64]|=uint64_t(1)<<(i%64);
    for (int i=0;i<p.positives;++i) {
        Row pins;
        for (int j=0;j<n;++j) if (point(i)[active[j]]==signs[active[j]]) pins.push_back(j);
        if (pins.empty()) return {};
        for (size_t w=0;w<words;++w) {
            uint64_t possible=~uint64_t(0);
            for (int j:pins) {
                possible&=off[j*words+w];
                if (!possible) break;
            }
            if (possible) return {};
        }
    }
    return signs;
}
} // namespace lut
#endif
