/*
 *  This file is part of DUCC.
 *
 *  DUCC is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  DUCC is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with DUCC; if not, write to the Free Software
 *  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 */

/*
 *  DUCC is being developed at the Max-Planck-Institut fuer Astrophysik
 */

/*
 *  Copyright (C) 2023-2026 Max-Planck-Society
 *  Author: Martin Reinecke
 */

#ifndef DUCC0_MCM_H
#define DUCC0_MCM_H

#include "ducc0/infra/simd.h"
#include "ducc0/infra/mav.h"
#include "ducc0/math/constants.h"
#include "ducc0/math/wigner3j.h"

namespace DUCC0_NAMESPACE {

namespace detail_mcm {

using namespace std;

static bool neededForToeplitz(int l1, int l2, int l_exact, int l_toeplitz, int dl_band)
  {
  if (l_exact<0) return true;  // we want everything
  if (l1<l2) swap(l1,l2);
  if (l2<=l_exact) return true;
  if (l2==l_toeplitz) return true;
  if ((l2<l_toeplitz) && (l1-l2<=dl_band)) return true;
  if (l1==l2) return true;
  return false;
  }

template<typename T> static void toeplitz_fill(const vmav<T,2> &mat,
  const cmav<T,1> &diag0, int l_exact, int l_toeplitz, int dl_band, size_t nthreads)
  {
  int s0=mat.shape(0), s1=mat.shape(1);
  int lmax=max(s0-1,s1-1);
  int lsmall=min(s0-1,s1-1);
  if ((l_exact<0) || (l_exact>=lmax))  // nothing to do
    return;
  MR_assert(l_toeplitz>=0, "l_toeplitz must not be negative if l_exact>=0");
  MR_assert(l_toeplitz<=lsmall, "l_toeplitz too large");
  MR_assert(l_exact<=lsmall, "l_exact too large");
  vector<double> diag(lmax+1);
  for (int l=0; l<=lmax; ++l)
    diag[l] = sqrt(double(diag0(l)));
  vector<double> row_toep(lmax+1-l_toeplitz);
  vector<double> row_exact(lmax+1-l_exact);
  if (s1>=s0)
    {
    for (int l=l_toeplitz; l<=lmax; ++l)
      row_toep[l-l_toeplitz] = mat(l_toeplitz,l)/(diag[l_toeplitz]*diag[l]);
    for (int l=l_exact; l<=lmax; ++l)
      row_exact[l-l_exact] = mat(l_exact,l)/(diag[l_exact]*diag[l]);
    }
  else
    {
    for (int l=l_toeplitz; l<=lmax; ++l)
      row_toep[l-l_toeplitz] = mat(l,l_toeplitz)/(diag[l_toeplitz]*diag[l]);
    for (int l=l_exact; l<=lmax; ++l)
      row_exact[l-l_exact] = mat(l,l_exact)/(diag[l_exact]*diag[l]);
    }

  execDynamic(lsmall-l_exact, nthreads, 8, [&](Scheduler &sched)
    {
    while (auto rng=sched.getNext())
      for (size_t xl1=rng.lo; xl1<rng.hi; ++xl1)
        {
        int l1 = int(xl1)+l_exact+1;
        for (int l2=l1+1; l2<=lmax; ++l2)
          {
          if ((l1<l_toeplitz)&&((l2-l1)<=dl_band))  // already computed exactly
            continue;
          if (l1==l_toeplitz)  // already computed exactly
            continue;
          T val=0;
          if ((l2-l1)<=(lmax-l_toeplitz))  // use column at l_toeplitz
            val = T(row_toep[l2-l1]*diag[l1]*diag[l2]);
          else  // use column at l_exact
            val = T(row_exact[l2-l1]*diag[l1]*diag[l2]);
          if (l2<s1) mat(l1,l2) = val;
          if (l2<s0) mat(l2,l1) = val;
          }
        }
    });
  }

template<DUCC0_SIMDLIKE Tsimd, typename Tout> inline void zero_mat
  (int el1, int el2, size_t s1_, size_t s2_, const vmav<Tout,3> &mat, const vmav<Tout,2> &diag)
  {
  int s1=int(s1_), s2=int(s2_);
  size_t nmat=mat.shape(0);
  constexpr auto vlen=int(Tsimd::size());
  for (size_t imat=0; imat<nmat; ++imat)
    {
    for (int k=0; k<vlen; ++k)
      {
      if ((el1<s1) && (el2+k<s2)) mat(imat, el1, el2+k) = Tout(0);
      if ((el2+k<s1) && (el1<s2)) mat(imat, el2+k, el1) = Tout(0);
      }
    if (el1==el2) diag(imat, el1) = Tout(0);
    }
  }

template<DUCC0_SIMDLIKE Tsimd, typename Tout, typename Tval> inline void store_mat02
  (int el1, int el2, size_t s1_, size_t s2_, const vector<int> &optype,
   const vmav<Tout,3> &mat, const vmav<Tout,2> &diag, const Tval &val)
  {
  int s1=int(s1_), s2=int(s2_);
  constexpr auto vlen=int(Tsimd::size());
  for (size_t ispec=0, imat=0; ispec<optype.size(); ++ispec)
    {
    auto op = optype[ispec];
    for (int k=0; k<vlen; ++k)
      {
      if ((el2+k<s1) && (el1<s2))
        {
        if (op==4)
          {
          mat(imat, el2+k, el1) = Tout(val[ispec][2][k]);
          mat(imat+1, el2+k, el1) = Tout(val[ispec][3][k]);
          }
        else
          mat(imat, el2+k, el1) = Tout(val[ispec][op][k]);
        }
      if ((el1<s1) && (el2+k<s2))
        {
        if (op==4)
          {
          mat(imat, el1, el2+k) = Tout(val[ispec][2][k]);
          mat(imat+1, el1, el2+k) = Tout(val[ispec][3][k]);
          }
        else
          mat(imat, el1, el2+k) = Tout(val[ispec][op][k]);
        }
      }
    if (el1==el2)
      {
      if (op==4)
        {
        diag(imat, el1) = Tout(val[ispec][2][0]);
        diag(imat+1, el1) = Tout(val[ispec][3][0]);
        }
      else
        diag(imat, el1) = Tout(val[ispec][op][0]);
      }
    imat += (op==4) ? 2 : 1;
    }
  }

template<size_t opmask, DUCC0_SIMDLIKE Tsimd, size_t nspec> inline array<array<Tsimd,4>,nspec> sum_wig_general
  (int el1, int el2, size_t lmax_spec, const Wigner3j_direct<Tsimd> &w3j,
   const vmav<double,2> &spec2)
  {
  int el3min = el2-el1;
  int el3max = el2+el1;
  int maxidx = min(el3max, int(lmax_spec));
  array<array<Tsimd,4>,nspec> val;
  for (size_t ispec=0; ispec<nspec; ++ispec)
    for (size_t j=0; j<4; ++j)
      val[ispec][j]=0;

  for (int el3=el3min, ofs=0; el3<=maxidx; el3+=2, ++ofs)
    {
    array<Tsimd,4> wigval=w3j.template calc<opmask>(ofs);
    for (size_t ispec=0; ispec<nspec; ++ispec)
      {
      if constexpr(opmask&7)
        {
        Tsimd sp = loadu<Tsimd>(&spec2(ispec,el3));
        if constexpr (opmask&1)
          val[ispec][0] += wigval[0]*sp;
        if constexpr (opmask&2)
          val[ispec][1] += wigval[1]*sp;
        if constexpr (opmask&4)
          val[ispec][2] += wigval[2]*sp;
        }
      if constexpr (opmask&8)
        val[ispec][3] += wigval[3]*loadu<Tsimd>(&spec2(ispec,el3+1));
      }
    }
  return val;
  }
template<size_t opmask, DUCC0_SIMDLIKE Tsimd, typename Tval> inline void sum_wig_general
  (int el1, int el2, size_t lmax_spec, size_t nspec, const Wigner3j_direct<Tsimd> &w3j,
   const vmav<double,2> &spec2, Tval &val)
  {
  int el3min = el2-el1;
  int el3max = el2+el1;
  int maxidx = min(el3max, int(lmax_spec));
  for (size_t ispec=0; ispec<nspec; ++ispec)
    for (size_t j=0; j<4; ++j)
      val[ispec][j]=0;

  for (int el3=el3min, ofs=0; el3<=maxidx; el3+=2, ++ofs)
    {
    array<Tsimd,4> wigval=w3j.template calc<opmask>(ofs);
    for (size_t ispec=0; ispec<nspec; ++ispec)
      {
      Tsimd sp = loadu<Tsimd>(&spec2(ispec,el3));
      if constexpr (opmask&1)
        val[ispec][0] += wigval[0]*sp;
      if constexpr (opmask&2)
        val[ispec][1] += wigval[1]*sp;
      if constexpr (opmask&4)
        val[ispec][2] += wigval[2]*sp;
      if constexpr (opmask&8)
        val[ispec][3] += wigval[3]*loadu<Tsimd>(&spec2(ispec,el3+1));
      }
    }
  }

template<size_t opmask, typename Tout> void coupling_matrix_rect(
  const cmav<double,2> &spec, const vmav<Tout,3> &mat,
  const vector<int> &optype, int l_exact, int l_toeplitz, int dl_band,
  size_t nthreads)
  {
  size_t nspec=spec.shape(0);
  MR_assert(optype.size()==nspec, "incorrect optype size");
  MR_assert(spec.shape(1)>=1, "lmax_spec is too small.");
  size_t nmat=0;
  for (auto op: optype)
    {
    MR_assert((op>=0) && (op<5), "bad optype entry");
    nmat += (op<4) ? 1 : 2;
    }
  MR_assert(mat.shape(0)==nmat, "incorrect number of output matrices");
  MR_assert(mat.size()>0, "matrix must not be zero-sized");
  size_t s1=mat.shape(1), s2=mat.shape(2);
  size_t lmax = max(s1-1, s2-1);
  size_t lsmall = min(s1-1, s2-1);
  auto lmax_spec = spec.shape(1)-1;
  using Tsimd = native_simd<double>;
  constexpr size_t vlen = Tsimd::size();
  auto lmax_spec_used = min(2*lmax, lmax_spec);
  auto spec2(vmav<double,2>::build_noncritical
    ({nspec, lmax_spec_used+1+vlen-1+1}, PAGE_IN(nthreads)));
  for (size_t l=0; l<=lmax_spec_used; ++l)
    for (size_t i=0; i<nspec; ++i)
      spec2(i,l) = spec(i,l)/fourpi*(2.*l+1.);
  for (size_t l=lmax_spec_used+1; l<spec2.shape(1); ++l)
    for (size_t i=0; i<nspec; ++i)
      spec2(i,l) = 0.;
  auto diag(vmav<Tout,2>::build_noncritical({nmat, lmax+1}));
  Wigner3j_direct_tables<Tsimd> wtables(lmax);
  execDynamic(lmax+1, nthreads, 1, [&](Scheduler &sched)
    {
    Wigner3j_direct<Tsimd> w3j(wtables);
    vmav<array<Tsimd,4>,1> val_({nspec});
    array<Tsimd,4> * DUCC0_RESTRICT val = val_.data();
    while (auto rng=sched.getNext()) for(int el1=int(rng.lo); el1<int(rng.hi); ++el1)
      {
      for (int el2=el1; el2<=((el1<=int(lsmall))?int(lmax):el1); el2+=vlen)
        {
        bool necessary=false;
        for (size_t i=0; i<vlen; ++i)
          if (neededForToeplitz(el1, el2+i, l_exact, l_toeplitz, dl_band))
            necessary=true;
        if (!necessary) continue;

        w3j.prep<opmask>(el1,el2);
        int el3min = el2-el1;
        if (el3min<=int(lmax_spec))
          {
          if (nspec==1)
            {
            auto val = sum_wig_general<opmask, Tsimd, 1> (el1, el2, lmax_spec, w3j, spec2);
            store_mat02<Tsimd, Tout> (el1, el2, s1, s2, optype, mat, diag, val);
            }
          else if (nspec==2)
            {
            auto val = sum_wig_general<opmask, Tsimd, 2> (el1, el2, lmax_spec, w3j, spec2);
            store_mat02<Tsimd, Tout> (el1, el2, s1, s2, optype, mat, diag, val);
            }
          else if (nspec==3)
            {
            auto val = sum_wig_general<opmask, Tsimd, 3> (el1, el2, lmax_spec, w3j, spec2);
            store_mat02<Tsimd, Tout> (el1, el2, s1, s2, optype, mat, diag, val);
            }
          else if (nspec==4)
            {
            auto val = sum_wig_general<opmask, Tsimd, 4> (el1, el2, lmax_spec, w3j, spec2);
            store_mat02<Tsimd, Tout> (el1, el2, s1, s2, optype, mat, diag, val);
            }
          else if (nspec<=50)
            {
            array<array<Tsimd,4>,50> val;
            sum_wig_general<opmask, Tsimd> (el1, el2, lmax_spec, nspec, w3j, spec2, val);
            store_mat02<Tsimd, Tout> (el1, el2, s1, s2, optype, mat, diag, val);
            }
          else
            {
            sum_wig_general<opmask, Tsimd> (el1, el2, lmax_spec, nspec, w3j, spec2, val);
            store_mat02<Tsimd, Tout> (el1, el2, s1, s2, optype, mat, diag, val);
            }
          }
        else
          zero_mat<Tsimd, Tout> (el1, el2, s1, s2, mat, diag);
        }
      }
    });
  if (l_exact>=0)
    for (size_t imat=0; imat<mat.shape(0); ++imat)
      toeplitz_fill(mat.sub(imat, slice(), slice()), diag.sub(imat, slice()), l_exact, l_toeplitz, dl_band, nthreads);
  }

/*
 *  Computation of the exact matrices with O(lmax^2) operations.
 *
 *  The coupling matrices are the matrix elements of a function of theta between
 *  the Wigner functions d^{l1}_{m,m'}(theta) and d^{l2}_{m,m'}(theta), with
 *  (m,m')=(0,0), (0,2) and (2,2) for 00, 02 and 22. Multiplication by
 *  cos(theta) can be done before or after that function, and turns d^l into a
 *  combination of d^{l-1}, d^l and d^{l+1}. For any spectrum, this implies
 *
 *    [c(l1+1) M(l1+1,l2) + c(l1) M(l1-1,l2)] / (2*l1+1) + b(l1) M'(l1,l2) =
 *    [c(l2+1) M(l1,l2+1) + c(l2) M(l1,l2-1)] / (2*l2+1) + b(l2) M'(l1,l2)
 *
 *  with c(l)=sqrt[(l^2-m^2)(l^2-m'^2)]/l and b(l)=m*m'/[l(l+1)].
 *  For 22, M is the part of the matrix with even l1+l2+l3 (i.e. ++) and M' the
 *  part with odd l1+l2+l3 (--), or the other way round. For 00 and 02, b=0.
 *
 *  This provides the row l1+1 (for all l2>l1) from the rows l1 and l1-1, without
 *  computing any Wigner 3j symbols.
 *  For 02 and 22, rounding errors grow like a power of l1, so the recursion is
 *  restarted a few times from explicit sums over Wigner 3j symbols.
 *
 *  Typical errors are 1e-14 to 1e-11 (the latter for spectra with a lot of
 *  power at high l) relative to the diagonal elements (for 02, to those of the 00
 *  and ++ matrices for the same spectrum). Elements which are much smaller than
 *  that therefore have larger relative errors than with explicit summation.
 *  The same is true for spectra that rise steeply with l, for which the diagonal
 *  elements vary a lot.
 */

enum class McmKind { k00, k02, k22 };

struct McmJob
  {
  size_t ispec;
  // indices of the output matrices for even and odd l1+l2+l3; -1 if not needed
  ptrdiff_t imat_even, imat_odd;
  };

// Explicit summation over Wigner 3j symbols for l1=el1 and el1<=l2<=el2max
template<McmKind kind> void mcm_direct_row(int el1, int el2max,
  const cmav<double,1> &spec2, size_t lmax_spec,
  const Wigner3j_direct_tables<native_simd<double>> &wtables,
  size_t nthreads, const vmav<double,1> &even, const vmav<double,1> &odd)
  {
  using Tsimd = native_simd<double>;
  constexpr int vlen = int(Tsimd::size());

  // larger l2 are zero
  el2max = int(min(size_t(el2max), size_t(el1)+lmax_spec));
  if (el2max<el1) return;
  // avoid threading overhead for small problems
  nthreads = min(nthreads, 1+size_t(el2max-el1)*size_t(el1)/100000);
  execDynamic(size_t((el2max-el1)/vlen+1), nthreads, 16, [&](Scheduler &sched)
    {
    constexpr size_t opmask = (kind==McmKind::k00) ? 1 : ((kind==McmKind::k02) ? 2 : 12);
    constexpr size_t idx = (kind==McmKind::k00) ? 0 : ((kind==McmKind::k02) ? 1 : 2);
    Wigner3j_direct<Tsimd> w3j(wtables);
    while (auto rng=sched.getNext()) for (auto i=rng.lo; i<rng.hi; ++i)
      {
      int el2 = el1+int(i)*vlen;
      w3j.template prep<opmask>(el1, el2);
      Tsimd veven=0, vodd=0;
      const int maxidx = min(el2+el1, int(lmax_spec));
      for (int el3=el2-el1, ofs=0; el3<=maxidx; el3+=2, ++ofs)
        {
        auto wigval = w3j.template calc<opmask>(ofs);
        veven += wigval[idx]*loadu<Tsimd>(&spec2(el3));
        if constexpr (kind==McmKind::k22)
          vodd += wigval[3]*loadu<Tsimd>(&spec2(el3+1));
        }
      for (int k=0; (k<vlen) && (el2+k<=el2max); ++k)
        {
        even(el2+k) = veven[k];
        if constexpr (kind==McmKind::k22)
          odd(el2+k) = vodd[k];
        }
      }
    });
  }

template<McmKind kind, typename Tout> class McmRecursion
  {
  private:
    static constexpr bool has_odd = (kind==McmKind::k22);
    static constexpr size_t npar = has_odd ? 2 : 1;
    static constexpr int lmin = (kind==McmKind::k00) ? 0 : 2;
    // Maximum ratio of l1 at the end and at the start of a recursion. The
    // rounding errors for 00 do not grow, for 02 (22) they grow like the ratio to
    // the power 2 (4).
    static constexpr int maxratio = (kind==McmKind::k00) ? 0 : ((kind==McmKind::k02) ? 32 : 8);
    // number of rows computed at once
    static constexpr int nblock = 64;
    // maximum number of columns computed at once
    static constexpr int tilewidth = 512;

    const cmav<double,2> &spec2;
    size_t lmax_spec;
    const vmav<Tout,3> &mat;
    const vmav<Tout,2> &diag;
    const vector<McmJob> &jobs;
    const Wigner3j_direct_tables<native_simd<double>> &wtables;
    size_t nthreads;
    int s1, s2, lmax;
    vector<double> up, down, dia;

    static double c(double l)
      {
      if constexpr (kind==McmKind::k00) return l;
      if constexpr (kind==McmKind::k02) return sqrt((l-2.)*(l+2.));
      return (l-2.)*(l+2.)/l;
      }
    static double b(double l)
      { return has_odd ? 4./(l*(l+1.)) : 0.; }

    // Write a rectangular part of a matrix, and its transpose.
    // The value for (l1,l2) is at buf[(l1-l1_lo)*stride + l2-l2_lo].
    void write_out(ptrdiff_t imat, const double *buf, size_t stride,
      int l1_lo, int l1_hi, int l2_lo, int l2_hi) const
      {
      if (imat<0) return;
      size_t im=size_t(imat);
      for (int l1=l1_lo; l1<l1_hi; ++l1)
        {
        const double *row = buf + size_t(l1-l1_lo)*stride;
        if ((l1>=l2_lo) && (l1<l2_hi)) diag(im,l1) = Tout(row[l1-l2_lo]);
        if (l1<s1)
          {
          int lo=max(l1,l2_lo), hi=min(l2_hi,s2);
          if (lo<hi)
            {
            Tout * DUCC0_RESTRICT ptr = &mat(im,l1,lo);
            auto str = mat.stride(2);
            row += lo-l2_lo;
            if (str==1)
              for (int i=0; i<hi-lo; ++i) ptr[i] = Tout(row[i]);
            else
              for (int i=0; i<hi-lo; ++i) ptr[i*str] = Tout(row[i]);
            }
          }
        }
      for (int l2=max(l1_lo,l2_lo); l2<min(l2_hi,s1); ++l2)
        for (int l1=l1_lo; l1<min(min(l1_hi,l2),s2); ++l1)
          mat(im,l2,l1) = Tout(buf[size_t(l1-l1_lo)*stride + size_t(l2-l2_lo)]);
      }

    // Computes rows with first<=l1<=last.
    void run_segment(int first, int last) const
      {
      // The recursion for l1+1 needs one more column for l1
      const int ltop = lmax+last-first;
      const size_t njobs = jobs.size();
      // current and next pairs of rows: (job, even/odd, l1-1 or l1, l2)
      vmav<double,4> buf0({njobs, npar, 2, size_t(ltop)+2}),
                     buf1({njobs, npar, 2, size_t(ltop)+2});
      const vmav<double,4> *cur=&buf0, *nxt=&buf1;

      // starting values
      for (size_t ijob=0; ijob<njobs; ++ijob)
        for (int i=0; (i<2) && (first+i<=last); ++i)
          mcm_direct_row<kind>(first+i, ltop-i,
            spec2.sub(jobs[ijob].ispec, slice()), lmax_spec, wtables, nthreads,
            buf0.sub(ijob, 0, i, slice()), buf0.sub(ijob, npar-1, i, slice()));
      for (size_t ijob=0; ijob<njobs; ++ijob)
        {
        write_out(jobs[ijob].imat_even, &buf0(ijob,0,0,first), 0, first, first+1, first, lmax+1);
        if constexpr (has_odd)
          write_out(jobs[ijob].imat_odd, &buf0(ijob,1,0,first), 0, first, first+1, first, lmax+1);
        }

      for (int l1=first+1; l1<=last; l1+=nblock)
        {
        const int nrows = min(nblock, last+1-l1);
        // range of columns needed after this block
        const int lo = l1, hi = lmax+last-(l1+nrows)+2;
        // avoid threading overhead for small problems
        const size_t nthr = min(nthreads, 1+size_t(hi-lo)*size_t(nrows)*njobs/100000);
        const size_t width = size_t(max(4*nblock, min(tilewidth, (hi-lo)/int(2*nthr)+1)));
        const size_t ntiles = size_t(hi-lo+int(width)-1)/width;
        execDynamic(ntiles*njobs, nthr, 1, [&](Scheduler &sched)
          {
          const size_t stride = width+2*nblock+4;
          // The two final rows are those needed by the next block.
          quick_array<double> buf(npar*(nblock+2)*stride);
          while (auto rng=sched.getNext()) for (auto itask=rng.lo; itask<rng.hi; ++itask)
            {
            const size_t ijob = itask%njobs;
            const int t0 = lo+int(itask/njobs)*int(width), t1 = min(t0+int(width), hi);
            // First column in the buffer
            const int ofs = max(l1-1, t0-nrows-1);
            array<double *,2> bufp{buf.data(), buf.data()+(npar-1)*(nblock+2)*stride};

            // row j in the buffer contains l1-1+j
            auto range = [&](int j)
              {
              return array<int,2>{max(l1-1+j, t0-(nrows+1-j)),
                                  min(lmax+last-(l1-1+j)+1, t1+(nrows+1-j))};
              };
            // elements with l2-l1>lmax_spec are zero
            const bool zero = size_t(ofs)>size_t(l1+nrows)+lmax_spec;
            if (zero)
              fill(buf.data(), buf.data()+buf.size(), 0.);
            else
              {
              for (size_t ip=0; ip<npar; ++ip)
                for (int j=0; j<2; ++j)
                  {
                  auto [r0, r1] = range(j);
                  const double *src = &(*cur)(ijob, ip, size_t(j), 0);
                  double *dst = bufp[ip]+size_t(j)*stride;
                  for (int l2=r0; l2<r1; ++l2)
                    dst[l2-ofs] = src[l2];
                  }

              for (int j=2; j<nrows+2; ++j)
                {
                const int l = l1+j-2;  // current value of l1; compute next one
                if (l>=last) break;
                const double cinv = 1./c(l+1.);
                const double f=(2.*l+1.)*cinv, g=c(l)*cinv, bl=b(l);
                auto [r0, r1] = range(j);
                const double * DUCC0_RESTRICT pup = up.data()+r0;
                const double * DUCC0_RESTRICT pdown = down.data()+r0;
                const double * DUCC0_RESTRICT e0 = bufp[0]+size_t(j-2)*stride+(r0-ofs);
                const double * DUCC0_RESTRICT e1 = e0+stride;
                double * DUCC0_RESTRICT e2 = bufp[0]+size_t(j)*stride+(r0-ofs);
                const int n = r1-r0;
                if constexpr (has_odd)
                  {
                  const double * DUCC0_RESTRICT pdia = dia.data()+r0;
                  const double * DUCC0_RESTRICT o0 = bufp[1]+size_t(j-2)*stride+(r0-ofs);
                  const double * DUCC0_RESTRICT o1 = o0+stride;
                  double * DUCC0_RESTRICT o2 = bufp[1]+size_t(j)*stride+(r0-ofs);
                  for (int i=0; i<n; ++i)
                    {
                    double d = pdia[i]-bl;
                    e2[i] = f*(pup[i]*e1[i+1] + pdown[i]*e1[i-1] + d*o1[i]) - g*e0[i];
                    o2[i] = f*(pup[i]*o1[i+1] + pdown[i]*o1[i-1] + d*e1[i]) - g*o0[i];
                    }
                  }
                else
                  for (int i=0; i<n; ++i)
                    e2[i] = f*(pup[i]*e1[i+1] + pdown[i]*e1[i-1]) - g*e0[i];
                }
              }

            const int w0 = t0, w1 = min(t1, lmax+1);
            if (w0<w1)
              {
              write_out(jobs[ijob].imat_even, bufp[0]+stride+(w0-ofs), stride, l1, l1+nrows, w0, w1);
              if constexpr (has_odd)
                write_out(jobs[ijob].imat_odd, bufp[1]+stride+(w0-ofs), stride, l1, l1+nrows, w0, w1);
              }
            if (l1+nrows<=last)
              for (size_t ip=0; ip<npar; ++ip)
                for (int j=0; j<2; ++j)
                  {
                  const double *src = bufp[ip]+size_t(nrows+j)*stride;
                  double *dst = &(*nxt)(ijob, ip, size_t(j), 0);
                  for (int l2=max(t0, l1-1+nrows+j); l2<min(t1, lmax+last-(l1-1+nrows+j)+1); ++l2)
                    dst[l2] = src[l2-ofs];
                  }
            }
          });
        swap(cur, nxt);
        }
      }

  public:
    McmRecursion(const cmav<double,2> &spec2_, size_t lmax_spec_,
      const vmav<Tout,3> &mat_, const vmav<Tout,2> &diag_,
      const vector<McmJob> &jobs_,
      const Wigner3j_direct_tables<native_simd<double>> &wtables_, size_t nthreads_)
      : spec2(spec2_), lmax_spec(lmax_spec_), mat(mat_), diag(diag_), jobs(jobs_),
        wtables(wtables_), nthreads(nthreads_), s1(int(mat.shape(1))),
        s2(int(mat.shape(2))), lmax(max(s1,s2)-1),
        up(2*lmax+3), down(2*lmax+3), dia(2*lmax+3)
      {
      for (int l=max(lmin,1); l<2*lmax+3; ++l)
        {
        up[l] = c(l+1.)/(2.*l+1.);
        down[l] = c(double(l))/(2.*l+1.);
        dia[l] = b(double(l));
        }
      if constexpr (kind==McmKind::k00) up[0] = 1.;
      }

    // Computes all elements with min(l1,l2)<=last
    void run(int last) const
      {
      // everything is zero for l1<lmin or l2<lmin
      for (const auto &job: jobs)
        for (auto imat: {job.imat_even, job.imat_odd})
          if (imat>=0)
            for (int l1=0; l1<lmin; ++l1)
              {
              for (int l2=0; l2<=lmax; ++l2)
                {
                if ((l1<s1) && (l2<s2)) mat(size_t(imat),l1,l2) = Tout(0);
                if ((l2<s1) && (l1<s2)) mat(size_t(imat),l2,l1) = Tout(0);
                }
              if (l1<=lmax) diag(size_t(imat),l1) = Tout(0);
              }
      while (last>=lmin)
        {
        int first = (maxratio==0) ? lmin : max(lmin, last/maxratio);
        run_segment(first, last);
        last = first-1;
        }
      }
  };

/** Computes mode coupling matrices for several spectra.
    See the documentation of the Python function for details. */
template<typename Tout> void coupling_matrix_rect_lewis(
  const cmav<double,2> &spec, const vmav<Tout,3> &mat,
  const vector<int> &optype, int l_exact, int l_toeplitz, int dl_band,
  size_t nthreads)
  {
  size_t nspec=spec.shape(0);
  MR_assert(optype.size()==nspec, "incorrect optype size");
  MR_assert(spec.shape(1)>=1, "lmax_spec is too small.");
  vector<McmJob> jobs00, jobs02, jobs22;
  size_t nmat=0;
  for (size_t ispec=0; ispec<nspec; ++ispec)
    {
    auto op = optype[ispec];
    MR_assert((op>=0) && (op<5), "bad optype entry");
    auto imat = ptrdiff_t(nmat);
    if (op==0) jobs00.push_back({ispec, imat, -1});
    if (op==1) jobs02.push_back({ispec, imat, -1});
    if (op==2) jobs22.push_back({ispec, imat, -1});
    if (op==3) jobs22.push_back({ispec, -1, imat});
    if (op==4) jobs22.push_back({ispec, imat, imat+1});
    nmat += (op<4) ? 1 : 2;
    }
  MR_assert(mat.shape(0)==nmat, "incorrect number of output matrices");
  MR_assert(mat.size()>0, "matrix must not be zero-sized");
  size_t lmax = max(mat.shape(1), mat.shape(2))-1;
  size_t lsmall = min(mat.shape(1), mat.shape(2))-1;
  constexpr size_t vlen = native_simd<double>::size();
  nthreads = adjust_nthreads(nthreads);

  // larger l3 do not contribute
  auto lmax_spec = min(2*lmax, spec.shape(1)-1);
  // zero padding for vectorized access
  vmav<double,2> spec2({nspec, lmax_spec+1+vlen});
  for (size_t i=0; i<nspec; ++i)
    for (size_t l=0; l<=lmax_spec; ++l)
      spec2(i,l) = spec(i,l)/fourpi*(2.*l+1.);

  auto diag(vmav<Tout,2>::build_noncritical({nmat, lmax+1}));
  // The Toeplitz approximation requires the diagonal up to lmax
  int last = int((l_exact>=0) ? lmax : lsmall);
  Wigner3j_direct_tables<native_simd<double>> wtables(lmax);
  if (!jobs00.empty())
    McmRecursion<McmKind::k00, Tout>(spec2, lmax_spec, mat, diag, jobs00, wtables, nthreads).run(last);
  if (!jobs02.empty())
    McmRecursion<McmKind::k02, Tout>(spec2, lmax_spec, mat, diag, jobs02, wtables, nthreads).run(last);
  if (!jobs22.empty())
    McmRecursion<McmKind::k22, Tout>(spec2, lmax_spec, mat, diag, jobs22, wtables, nthreads).run(last);

  if (l_exact>=0)
    for (size_t imat=0; imat<mat.shape(0); ++imat)
      toeplitz_fill(mat.sub(imat, slice(), slice()), diag.sub(imat, slice()), l_exact, l_toeplitz, dl_band, nthreads);
  }
}

using detail_mcm::coupling_matrix_rect;
using detail_mcm::coupling_matrix_rect_lewis;

}

#endif
