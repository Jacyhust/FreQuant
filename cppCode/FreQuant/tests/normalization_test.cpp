#include "frequant_cpu.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace cpu_cpp_baselines;
int main() {
    for (int s : {8,16,32}) {
        FreQuantConfig cfg; cfg.s=s; cfg.B=4;
        FreQuantCode codes; codes.bits=4; codes.codes.resize(2,s);
        codes.codes.row(0).setConstant(3); codes.codes.row(1).setConstant(5);
        FreQuantCpu orthogonal(16,cfg,true), gaussian(16,cfg,false);
        // With w=1, Gaussian independent rows estimate distance 2.
        // Full orthogonal rows (s=d) reconstruct centers at distance 8.
        // Other s values apply only the documented energy correction.
        assert(std::abs(gaussian.estimate_closed_form(codes,0,codes,1)-2.f)<1e-6);
        assert(std::abs(orthogonal.estimate_closed_form(codes,0,codes,1)-8.f)<1e-6);
        assert(FreQuantCpu::rank_score(codes,0,codes,1)==4*s);
        orthogonal.build_lookup_table(); gaussian.build_lookup_table();
        assert(std::abs(orthogonal.estimate_lookup_table(codes,0,codes,1)-8.f)<1e-6);
        assert(std::abs(gaussian.estimate_lookup_table(codes,0,codes,1)-2.f)<1e-6);
        bool rejected=false;
        try { orthogonal.estimate_bias_corrected(codes,0,codes,1); }
        catch(const std::logic_error&) { rejected=true; }
        assert(rejected);
    }
    std::cout << "PASS: Gaussian/full/partial/block normalization, LUT equivalence, unchanged rank score, likelihood scope\n";
}
