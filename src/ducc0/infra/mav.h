/*! \file ducc0/infra/mav.h
 *  Classes for dealing with multidimensional arrays
 *
 *  \copyright Copyright (C) 2019-2026 Max-Planck-Society
 *  \copyright Copyright (C) 2026 Philipp Arras
 *  \author Martin Reinecke
 *  \author Philipp Arras
 *  */

/* SPDX-License-Identifier: BSD-3-Clause OR GPL-2.0-or-later */

/*
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/*
 *  This code is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  This code is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this code; if not, write to the Free Software
 *  Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 */

#ifndef DUCC0_MAV_H
#define DUCC0_MAV_H

#include <algorithm>
#include <array>
#ifndef DUCC0_CPP17_MODE
#include <span>
#endif
#include <vector>
#include <memory>
#include <numeric>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <tuple>
#include "ducc0/infra/useful_macros.h"
#include "ducc0/infra/type_concepts.h"
#include "ducc0/infra/error_handling.h"
#include "ducc0/infra/aligned_array.h"
#include "ducc0/infra/misc_utils.h"
#include "ducc0/infra/threading.h"

namespace DUCC0_NAMESPACE {

namespace detail_mav {

using namespace std;

struct uninitialized_dummy {};
inline constexpr uninitialized_dummy UNINITIALIZED;

static inline void page_in_memory2(char *ptr, size_t sz, size_t nthreads=1)
  {
  if (sz==0) return;
// FIXME: can we determine the real page size for the underlying chunk of memory?
  size_t pagesize = 4096;
  size_t npages = (sz+pagesize-1)/pagesize;
// FIXME: perhaps reduce nthreads if number of pages is low?
  nthreads = min(npages, max(size_t(1), npages/1024));
  execParallel(npages, nthreads, [&](size_t lo, size_t hi) {
  for (size_t i=lo; i<hi; ++i)
    ptr[i*pagesize]=char(1);  // touch the memory page with a write access
    });
  }
template<typename T> void page_in_memory(T *ptr, size_t sz, size_t nthreads=1)
  { page_in_memory2(reinterpret_cast<char *>(ptr), sizeof(T)*sz, nthreads); }

struct PAGE_IN
  {
  size_t nthreads;
  explicit PAGE_IN(size_t nthreads_) : nthreads(nthreads_) {}
  };

template<typename T> class cmembuf
  {
  protected:
    // ptr.get() is the data pointer. Ownership is type-erased in the control
    // block (none for externally owned data), so any kind of memory fits.
    shared_ptr<T> ptr;

    cmembuf(const T *d_, const cmembuf &other)
      : ptr(other.ptr, const_cast<T *>(d_)) {}
    // takes ownership of a container with a data() member
    template<typename C> explicit cmembuf(shared_ptr<C> c)
      : ptr(c, c->data()) {}

    // externally owned data pointer
    explicit cmembuf(const T *d_)
      : cmembuf(d_, cmembuf()) {}
    // share another memory buffer, but read-only
    cmembuf(const cmembuf &other) = default;
    explicit cmembuf(size_t sz)
      : cmembuf(make_shared<vector<T>>(sz)) {}
    cmembuf(size_t sz, uninitialized_dummy)
      : cmembuf(make_shared<quick_array<T>>(sz))
      {
#if 0 // "poison" the array with a fixed value; use for debugging
      for (size_t i=0; i<sz; ++i) ptr.get()[i]=T(42000000);
#endif
      }
    cmembuf(size_t sz, PAGE_IN page_in)
      : cmembuf(sz, UNINITIALIZED)
      { page_in_memory(ptr.get(), sz, page_in.nthreads); }
    // take over another memory buffer
    cmembuf(cmembuf &&other) = default;

  public:
    cmembuf() {}
    void assign(const cmembuf &other)
      { ptr = other.ptr; }
    // read access to element #i
    template<DUCC0_INTEGRAL I> const T &raw(I i) const
      { return data()[i]; }
    // read access to data area
    const T *data() const
      { return ptr.get(); }

    // prefetch the specified element for reading
    template<DUCC0_INTEGRAL I> void prefetch_r(I i) const
      { DUCC0_PREFETCH_R(&data()[i]); }
    template<DUCC0_INTEGRAL I> void prefetch_w(I i) const
      { DUCC0_PREFETCH_W(&data()[i]); }
  };

inline constexpr size_t MAXIDX=numeric_limits<size_t>::max();

struct slice
  {
  size_t beg, end;
  ptrdiff_t step;
  slice() : beg(0), end(MAXIDX), step(1) {}
  slice(size_t idx) : beg(idx), end(idx), step(1) {}
  slice(size_t beg_, size_t end_, ptrdiff_t step_=1)
    : beg(beg_), end(end_), step(step_)
    {
    MR_assert(step!=0, "slice step must not be 0");
    // FIXME: support (MAXIDX,MAXIDX,-1) and similar? (reversal)
    if ((beg!=end) && (end!=MAXIDX))
      MR_assert((beg<end)!=(step<0), "step does not match begin, end ordering");
    }

  size_t size(size_t shp) const
    {
    if (beg==end) return 0;
    if (step>0) return (min(shp,end)-beg+step-1)/step;
    // negative step
    if (end==MAXIDX)
      return (beg-step)/(-step);
    return (beg-end-step-1)/(-step);
    }
  };

#ifdef DUCC0_CPP17_MODE
/// Helper class containing shape and stride information of an `fmav` object
class fmav_info
  {
  public:
    /// vector of nonnegative integers for storing the array shape
    using shape_t = vector<size_t>;
    /// vector of integers for storing the array strides
    using stride_t = vector<ptrdiff_t>;

  protected:
    shape_t shp;
    stride_t str;
    size_t sz;

    static stride_t shape2stride(const shape_t &shp)
      {
      auto ndim = shp.size();
      // MR using the static_cast just to avoid a GCC warning.
//      stride_t res(ndim);
      stride_t res(static_cast<int>(ndim));
      if (ndim==0) return res;
      res[ndim-1]=1;
      for (size_t i=2; i<=ndim; ++i)
        res[ndim-i] = res[ndim-i+1]*ptrdiff_t(shp[ndim-i+1]);
      return res;
      }
    template<typename... Ns> ptrdiff_t getIdx(size_t dim, size_t n, Ns... ns) const
      { return str[dim]*ptrdiff_t(n) + getIdx(dim+1, ns...); }
    ptrdiff_t getIdx(size_t dim, size_t n) const
      { return str[dim]*ptrdiff_t(n); }
    ptrdiff_t getIdx(size_t /*dim*/) const
      { return 0; }

  public:
    /// Constructs a 1D object with all extents and strides set to zero.
    fmav_info() : shp(1,0), str(1,0), sz(0) {}
    /// Constructs an object with the given shape and stride.
    fmav_info(const shape_t &shape_, const stride_t &stride_)
      : shp(shape_), str(stride_),
        sz(accumulate(shp.begin(),shp.end(),size_t(1),multiplies<>()))
      {
      MR_assert(shp.size()==str.size(), "dimensions mismatch");
      }
    /// Constructs an object with the given shape and computes the strides
    /// automatically, assuming a C-contiguous memory layout.
    fmav_info(const shape_t &shape_)
      : fmav_info(shape_, shape2stride(shape_)) {}
    void assign(const fmav_info &other)
      {
      shp = other.shp;
      str = other.str;
      sz = other.sz;
      }
    /// Returns the dimensionality of the object.
    size_t ndim() const { return shp.size(); }
    /// Returns the total number of entries in the object.
    size_t size() const { return sz; }
    /// Returns the shape of the object.
    const shape_t &shape() const { return shp; }
    /// Returns the length along dimension \a i.
    size_t shape(size_t i) const { return shp[i]; }
    /// Returns the strides of the object.
    const stride_t &stride() const { return str; }
    /// Returns the stride along dimension \a i.
    const ptrdiff_t &stride(size_t i) const { return str[i]; }
    /// Returns true iff the last dimension has stride 1.
    /**  Typically used for optimization purposes. */
    bool last_contiguous() const
      { return ((ndim()==0) || (str.back()==1)); }
    /** Returns true iff the object is C-contiguous, i.e. if the stride of the
     *  last dimension is 1, the stride for the next-to-last dimension is the
     *  shape of the last dimension etc. */
    bool contiguous() const
      {
      auto ndim = shp.size();
      ptrdiff_t stride=1;
      for (size_t i=0; i<ndim; ++i)
        {
        if ((shp[ndim-1-i]!=1) && (str[ndim-1-i]!=stride))
          return false;
        stride *= ptrdiff_t(shp[ndim-1-i]);
        }
      return true;
      }
    /// Returns true iff this->shape and \a other.shape match.
    bool conformable(const fmav_info &other) const
      { return shp==other.shp; }
    /// Returns the one-dimensional index of an entry from the given
    /// multi-dimensional index tuple, taking strides into account.
    template<typename... Ns> ptrdiff_t idx(Ns... ns) const
      {
      MR_assert(ndim()==sizeof...(ns), "incorrect number of indices");
      return getIdx(0, ns...);
      }
    ptrdiff_t idx(const shape_t &ns) const
      {
      MR_assert(ndim()==ns.size(), "incorrect number of indices");
      ptrdiff_t res = 0;
      for (size_t i=0; i<ndim(); ++i) res += str[i]*ptrdiff_t(ns[i]);
      return res;
      }
    template<typename RAiter> ptrdiff_t idxval(RAiter beg, RAiter end) const
      {
      MR_assert(ndim()==size_t(end-beg), "incorrect number of indices");
      ptrdiff_t res = 0;
      for (size_t i=0; i<ndim(); ++i, ++beg) res += str[i]* ptrdiff_t(*beg);
      return res;
      }
    /// Returns the common broadcast shape of *this and \a shp2
    shape_t bcast_shape(const shape_t &shp2) const
      {
      shape_t res(max(shp.size(), shp2.size()), 1);
      for (size_t i=0; i<shp.size(); ++i)
        res[i+res.size()-shp.size()] = shp[i];
      for (size_t i=0; i<shp2.size(); ++i)
        {
        size_t i2 = i+res.size()-shp2.size();
        if (res[i2]==1)
          res[i2] = shp2[i];
        else
          MR_assert((res[i2]==shp2[i])||(shp2[i]==1),
            "arrays cannot be broadcast together");
        }
      return res;
      }
    void bcast_to_shape(const shape_t &shp2)
      {
      MR_assert(shp2.size()>=shp.size(), "cannot reduce dimensionality");
      stride_t newstr(shp2.size(), 0);
      for (size_t i=0; i<shp.size(); ++i)
        {
        size_t i2 = i+shp2.size()-shp.size();
        if (shp[i]!=1)
          {
          MR_assert(shp[i]==shp2[i2], "arrays cannot be broadcast together");
          newstr[i2] = str[i];
          }
        }
      shp = shp2;
      str = newstr;
      }

    void swap_axes(size_t ax0, size_t ax1)
      {
      MR_assert(ax0<ndim() && ax1<ndim(), "bad axes");
      if (ax0==ax1) return;
      swap(shp[ax0], shp[ax1]);
      swap(str[ax0], str[ax1]);
      }

    fmav_info extend_and_broadcast(const shape_t &new_shape,
      const shape_t &axpos) const
      {
      MR_assert(new_shape.size()>=ndim(),
        "new shape smaller than original one");
      MR_assert(axpos.size()==ndim(), "bad axpos size");
      stride_t new_stride(new_shape.size(), 0);
      vector<uint8_t> used(new_shape.size(),0);
      for (size_t i=0; i<ndim(); ++i)
        {
        MR_assert(axpos[i]<new_shape.size(), "bad axis number");
        MR_assert(shp[i]==new_shape[axpos[i]], "axis length mismatch");
        MR_assert(used[axpos[i]]==0, "repeated axis position");
        used[axpos[i]]=1;
        new_stride[axpos[i]] = str[i];
        }
      return fmav_info(new_shape, new_stride);
      }
    fmav_info extend_and_broadcast(const shape_t &new_shape,
      size_t firstaxis) const
      {
      shape_t axpos(ndim());
      std::iota(axpos.begin(), axpos.end(), firstaxis);
      return extend_and_broadcast(new_shape, axpos);
      }
    fmav_info transpose(const shape_t &axes) const
      {
      MR_assert(axes.size()==ndim(), "bad axes length");
      shape_t shp2(ndim());
      stride_t str2(ndim());
      shape_t control(ndim(),0);
      for (size_t i=0; i<ndim(); ++i)
        {
        MR_assert(axes[i]<ndim(), "invalid axis number");
        MR_assert(control[axes[i]]==0, "repeated axis");
        control[axes[i]] = 1;
        shp2[i] = shp[axes[i]];
        str2[i] = str[axes[i]];
        }
      return fmav_info(shp2, str2);
      }
  protected:
    auto subdata(const vector<slice> &slices) const
      {
      auto ndim = shp.size();
      shape_t nshp(ndim);
      stride_t nstr(ndim);
      MR_assert(slices.size()==ndim, "incorrect number of slices");
      size_t n0=0;
      for (auto x:slices) if (x.beg==x.end) ++n0;
      ptrdiff_t nofs=0;
      nshp.resize(ndim-n0);
      nstr.resize(ndim-n0);
      for (size_t i=0, i2=0; i<ndim; ++i)
        {
        if (shp[i]==0)
          {
          MR_assert((slices[i].beg==0) && (slices[i].end==MAXIDX),
            "bad subset");
          nshp[i2]=0;
          nstr[i2]=0;
          ++i2;
          }
        else
          {
          MR_assert(slices[i].beg<shp[i], "bad subset");
          nofs+=slices[i].beg*str[i];
          if (slices[i].beg!=slices[i].end)
            {
            auto ext = slices[i].size(shp[i]);
            MR_assert(slices[i].beg+(ext-1)*slices[i].step<shp[i], "bad subset");
            nshp[i2]=ext; nstr[i2]=slices[i].step*str[i];
            ++i2;
            }
          }
        }
      return make_tuple(fmav_info(nshp, nstr), nofs);
      }
  };

/// Helper class containing shape and stride information of a `mav` object
template<template<typename, size_t> typename Tcontainer, size_t ndim> class mav_info_proto
  {
  public:
    /// Fixed-size array of nonnegative integers for storing the array shape
    using shape_t = Tcontainer<size_t, ndim>;
    /// Fixed-size array of integers for storing the array strides
    using stride_t = Tcontainer<ptrdiff_t, ndim>;

  protected:
    shape_t shp;
    stride_t str;
    size_t sz;

    static stride_t shape2stride(const shape_t &shp)
      {
      stride_t res;
      if constexpr (ndim==0) return res;
      res[ndim-1]=1;
      for (size_t i=2; i<=ndim; ++i)
        res[ndim-i] = res[ndim-i+1]*ptrdiff_t(shp[ndim-i+1]);
      return res;
      }
    template<typename... Ns> ptrdiff_t getIdx(size_t dim, size_t n, Ns... ns) const
      { return str[dim]*n + getIdx(dim+1, ns...); }
    ptrdiff_t getIdx(size_t dim, size_t n) const
      { return str[dim]*n; }
    ptrdiff_t getIdx(size_t /*dim*/) const
      { return 0; }

  public:
    /// Constructs an object with all extents and strides set to zero.
    mav_info_proto() : sz(0)
      {
      for (size_t i=0; i<ndim; ++i)
        { shp[i]=0; str[i]=0; }
      }
    /// Constructs an object with the given shape and stride.
    mav_info_proto(const shape_t &shape_, const stride_t &stride_)
      : shp(shape_), str(stride_),
        sz(accumulate(shp.begin(),shp.end(),size_t(1),multiplies<>())) {}
    /// Constructs an object with the given shape and computes the strides
    /// automatically, assuming a C-contiguous memory layout.
    mav_info_proto(const shape_t &shape_)
      : mav_info_proto(shape_, shape2stride(shape_)) {}
    mav_info_proto(const fmav_info &inp)
      {
      MR_assert(inp.ndim()==ndim, "dimensionality mismatch");
      sz=1;
      for (size_t i=0; i<ndim; ++i)
        {
        shp[i] = inp.shape(i);
        sz *= shp[i];
        str[i] = inp.stride(i);
        }
      }
    void assign(const mav_info_proto &other)
      {
      shp = other.shp;
      str = other.str;
      sz = other.sz;
      }
    /// Returns the total number of entries in the object.
    size_t size() const { return sz; }
    /// Returns the shape of the object.
    const shape_t &shape() const { return shp; }
    /// Returns the length along dimension \a i.
    size_t shape(size_t i) const { return shp[i]; }
    /// Returns the strides of the object.
    const stride_t &stride() const { return str; }
    /// Returns the stride along dimension \a i.
    const ptrdiff_t &stride(size_t i) const { return str[i]; }
    /// Returns true iff the last dimension has stride 1.
    /**  Typically used for optimization purposes. */
    bool last_contiguous() const
      { return ((ndim==0) || (str.back()==1)); }
    /** Returns true iff the object is C-contiguous, i.e. if the stride of the
     *  last dimension is 1, the stride for the next-to-last dimension is the
     *  shape of the last dimension etc. */
    bool contiguous() const
      {
      ptrdiff_t stride=1;
      for (size_t i=0; i<ndim; ++i)
        {
        if ((shp[ndim-1-i]!=1) && (str[ndim-1-i]!=stride))
          return false;
        stride *= ptrdiff_t(shp[ndim-1-i]);
        }
      return true;
      }
    /// Returns true iff this->shape and \a other.shape match.
    bool conformable(const mav_info_proto &other) const
      { return shp==other.shp; }
    /// Returns true iff this->shape and \a other match.
    bool conformable(const shape_t &other) const
      { return shp==other; }
    /// Returns the one-dimensional index of an entry from the given
    /// multi-dimensional index tuple, taking strides into account.
    template<typename... Ns> ptrdiff_t idx(Ns... ns) const
      {
      static_assert(ndim==sizeof...(ns), "incorrect number of indices");
      return getIdx(0, ns...);
      }
    template<size_t nd2>
    mav_info_proto<Tcontainer, nd2> extend_and_broadcast(const Tcontainer<size_t, nd2> &new_shape,
      const vector<size_t> &axpos) const
      {
      static_assert(nd2>=ndim, "new shape smaller than original one");
      MR_assert(axpos.size()==ndim, "bad axpos size");
      Tcontainer<ptrdiff_t, nd2> new_stride;
      fill(new_stride.begin(), new_stride.end(), 0);
      Tcontainer<uint8_t, nd2> used;
      fill(used.begin(), used.end(), 0);
      for (size_t i=0; i<ndim; ++i)
        {
        MR_assert(axpos[i]<nd2, "bad axis number");
        MR_assert(shp[i]==new_shape[axpos[i]], "axis length mismatch");
        MR_assert(used[axpos[i]]==0, "repeated axis position");
        used[axpos[i]]=1;
        new_stride[axpos[i]] = str[i];
        }
      return mav_info_proto<Tcontainer, nd2>(new_shape, new_stride);
      }
    template<size_t nd2>
    mav_info_proto<Tcontainer, nd2> extend_and_broadcast(const Tcontainer<size_t, nd2> &new_shape,
      size_t firstaxis) const
      {
      vector<size_t> axpos(ndim);
      std::iota(axpos.begin(), axpos.end(), firstaxis);
      return extend_and_broadcast(new_shape, axpos);
      }
    void swap_axes(size_t ax0, size_t ax1)
      {
      MR_assert(ax0<ndim && ax1<ndim, "bad axes");
      if (ax0==ax1) return;
      swap(shp[ax0], shp[ax1]);
      swap(str[ax0], str[ax1]);
      }
    mav_info_proto transpose(const shape_t &axes) const
      {
      shape_t shp2;
      stride_t str2;
      shape_t control;
      for (auto &c:control) c=0;
      for (size_t i=0; i<ndim; ++i)
        {
        MR_assert(axes[i]<ndim, "invalid axis number");
        MR_assert(control[axes[i]]==0, "repeated axis");
        control[axes[i]] = 1;
        shp2[i] = shp[axes[i]];
        str2[i] = str[axes[i]];
        }
      return mav_info_proto(shp2, str2);
      }
    mav_info_proto<Tcontainer, ndim+1> prepend_1() const
      {
      typename mav_info_proto<Tcontainer, ndim+1>::shape_t newshp;
      typename mav_info_proto<Tcontainer, ndim+1>::stride_t newstr;
      newshp[0] = 1;
      newstr[0] = 0;
      for (size_t i=0; i<ndim; ++i)
        {
        newshp[i+1] = shp[i];
        newstr[i+1] = str[i];
        }
      return mav_info_proto<Tcontainer, ndim+1>(newshp, newstr);
      }

  protected:
    template<size_t nd2> auto subdata(const vector<slice> &slices) const
      {
      MR_assert(slices.size()==ndim, "bad number of slices");
      Tcontainer<size_t, nd2> nshp;
      Tcontainer<ptrdiff_t, nd2> nstr;

      // unnecessary, but gcc warns otherwise
      for (size_t i=0; i<nd2; ++i) nshp[i]=nstr[i]=0;

      size_t n0=0;
      for (auto x:slices) if (x.beg==x.end) ++n0;
      MR_assert(n0+nd2==ndim, "bad extent");
      ptrdiff_t nofs=0;
      for (size_t i=0, i2=0; i<ndim; ++i)
        {
        if (shp[i]==0)
          {
          MR_assert((slices[i].beg==0) && (slices[i].end==MAXIDX),
            "bad subset");
          nshp[i2]=0;
          nstr[i2]=0;
          ++i2;
          }
        else
          {
          MR_assert(slices[i].beg<shp[i], "bad subset");
          nofs+=slices[i].beg*str[i];
          if (slices[i].beg!=slices[i].end)
            {
            auto ext = slices[i].size(shp[i]);
            MR_assert(slices[i].beg+(ext-1)*slices[i].step<shp[i], "bad subset");
            nshp[i2]=ext; nstr[i2]=slices[i].step*str[i];
            ++i2;
            }
          }
        }
      return make_tuple(mav_info_proto<Tcontainer, nd2>(nshp, nstr), nofs);
      }
  };

template<size_t ndim> using mav_info = mav_info_proto<std::array, ndim>;

template<typename T> class cfmav: public fmav_info, public cmembuf<T>
  {
  protected:
    using tbuf = cmembuf<T>;
    using tinfo = fmav_info;
    using fmav_info::idx;

    // NOTE: assert_compactness is false for a fully reversed contiguous array.
    void assert_compactness() const
      {
      ptrdiff_t ofs=0;
      for (size_t i=0; i<ndim(); ++i)
        ofs += (ptrdiff_t(shp[i])-1)*str[i];
      MR_assert(ofs+1==ptrdiff_t(size()), "array is not compact");
      }

  public:
    using value_type = T;
    using typename tinfo::shape_t;
    using typename tinfo::stride_t;
    using tbuf::raw, tbuf::data;


  protected:
    cfmav(const shape_t &shp_)
      : tinfo(shp_), tbuf(size()) {}
    cfmav(const shape_t &shp_, uninitialized_dummy)
      : tinfo(shp_), tbuf(size(), UNINITIALIZED) {}
    cfmav(const shape_t &shp_, PAGE_IN page_in)
      : tinfo(shp_), tbuf(size(), page_in) {}
    cfmav(const shape_t &shp_, const stride_t &str_, uninitialized_dummy)
      : tinfo(shp_, str_), tbuf(size(), UNINITIALIZED)
      { assert_compactness(); }
    cfmav(const shape_t &shp_, const stride_t &str_, PAGE_IN page_in)
      : tinfo(shp_, str_), tbuf(size(), page_in)
      { assert_compactness(); }
    cfmav(const fmav_info &info, const tbuf &buf)
      : tinfo(info), tbuf(buf) {}
    cfmav(const fmav_info &info, const T *d_, const tbuf &buf)
      : tinfo(info), tbuf(d_, buf) {}

  public:
    cfmav() {}
    cfmav(const T *d_, const shape_t &shp_, const stride_t &str_)
      : tinfo(shp_, str_), tbuf(d_) {}
    cfmav(const T *d_, const shape_t &shp_)
      : tinfo(shp_), tbuf(d_) {}
    cfmav(const T* d_, const tinfo &info)
      : tinfo(info), tbuf(d_) {}

    cfmav(const tbuf &buf, const shape_t &shp_, const stride_t &str_)
      : tinfo(shp_, str_), tbuf(buf) {}

    // no-op. Needed for template tricks.
    cfmav to_fmav() const { return *this; }

    void assign(const cfmav &other)
      {
      tinfo::assign(other);
      tbuf::assign(other);
      }

    /// Returns the data entry at the given set of indices.
    template<typename... Ns> const T &operator()(Ns... ns) const
      { return raw(idx(ns...)); }
    const T &operator()(const shape_t &ns) const
      { return raw(idx(ns)); }
    template<typename RAiter> const T& val(RAiter beg, RAiter end) const
      { return raw(idxval(beg, end)); }

    template<typename... Ns> void prefetch_r(Ns... ns) const
      { cmembuf<T>::prefetch_r(idx(ns...)); }
    void prefetch_r(const shape_t &ns) const
      { cmembuf<T>::prefetch_r(idx(ns)); }

    cfmav subarray(const vector<slice> &slices) const
      {
      auto [ninfo, nofs] = subdata(slices);
      return cfmav(ninfo, tbuf::data()+nofs, *this);
      }
    cfmav extend_and_broadcast(const shape_t &new_shape, const shape_t &axpos) const
      {
      return cfmav(fmav_info::extend_and_broadcast(new_shape, axpos), *this);
      }
    cfmav extend_and_broadcast(const shape_t &new_shape, size_t firstaxis) const
      {
      return cfmav(fmav_info::extend_and_broadcast(new_shape, firstaxis), *this);
      }
    cfmav transpose(const shape_t &axes) const
      {
      return cfmav(static_cast<const tinfo *>(this)->transpose(axes),
                   *static_cast<const tbuf *>(this));
      }
  };

template<typename T> cfmav<T> subarray
  (const cfmav<T> &arr, const vector<slice> &slices)
  { return arr.subarray(slices); }

template<typename T> class vfmav: public cfmav<T>
  {
  protected:
    using tbuf = cmembuf<T>;
    using tinfo = fmav_info;
    using tinfo::shp, tinfo::str;
    using fmav_info::idx;

  public:
    using value_type = T;
    using typename tinfo::shape_t;
    using typename tinfo::stride_t;
    using tinfo::size, tinfo::shape, tinfo::stride;

  protected:
    vfmav(const fmav_info &info, const tbuf &buf)
      : cfmav<T>(info, buf) {}
    vfmav(const fmav_info &info, T *d_, const tbuf &buf)
      : cfmav<T>(info, d_, buf) {}

  public:
    using tbuf::data, tinfo::ndim;
    vfmav() {}
    vfmav(T *d_, const fmav_info &info)
      : cfmav<T>(d_, info) {}
    vfmav(T *d_, const shape_t &shp_, const stride_t &str_)
      : cfmav<T>(d_, shp_, str_) {}
    vfmav(T *d_, const shape_t &shp_)
      : cfmav<T>(d_, shp_) {}
    vfmav(const shape_t &shp_)
      : cfmav<T>(shp_) {}
    vfmav(const shape_t &shp_, uninitialized_dummy)
      : cfmav<T>(shp_, UNINITIALIZED) {}
    vfmav(const shape_t &shp_, PAGE_IN page_in)
      : cfmav<T>(shp_, page_in) {}
    vfmav(const shape_t &shp_, const stride_t &str_, uninitialized_dummy)
      : cfmav<T>(shp_, str_, UNINITIALIZED) {}
    vfmav(const shape_t &shp_, const stride_t &str_, PAGE_IN page_in)
      : cfmav<T>(shp_, str_, page_in) {}
    vfmav(tbuf &buf, const shape_t &shp_, const stride_t &str_)
      : cfmav<T>(buf, shp_, str_) {}

    T *data() const
     { return const_cast<T *>(tbuf::data()); }
    template<typename I> T &raw(I i) const
      { return data()[i]; }

    // no-op. Needed for template tricks.
    using cfmav<T>::to_fmav;
    vfmav to_fmav() const { return *this; }

    void assign(const vfmav &other)
      {
      fmav_info::assign(other);
      cmembuf<T>::assign(other);
      }

    template<typename... Ns> T &operator()(Ns... ns) const
      { return raw(idx(ns...)); }
    T &operator()(const shape_t &ns) const
      { return raw(idx(ns)); }
    using cfmav<T>::val;
    template<typename RAiter> T& val(RAiter beg, RAiter end) const
      { return raw(idxval(beg, end)); }

    using cfmav<T>::prefetch_r;
    template<typename... Ns> void prefetch_w(Ns... ns) const
      { cmembuf<T>::prefetch_w(idx(ns...)); }
    void prefetch_r(const shape_t &ns) const
      { cmembuf<T>::prefetch_w(idx(ns)); }

    vfmav subarray(const vector<slice> &slices) const
      {
      auto [ninfo, nofs] = tinfo::subdata(slices);
      return vfmav(ninfo, data()+nofs, *this);
      }
    /** Returns a writable fmav with the specified shape.
     *  The strides are chosen in such a way that critical strides (multiples
     *  of 4096 bytes) along any dimension are avoided, by enlarging the
     *  allocated memory slightly if necessary.
     *  \a init is forwarded to the constructor (e.g., UNINITIALIZED or
     *  PAGE_IN). Without it, the array data is default-initialized. */
    template<typename... Tinit>
    static vfmav build_noncritical(const shape_t &shape, Tinit... init)
      {
      auto shape2 = noncritical_shape(shape, sizeof(T));
      vfmav tmp(shape2, init...);
      if (shape2==shape) return tmp;
      vector<slice> slc(shape.size());
      for (size_t i=0; i<shape.size(); ++i) slc[i] = slice(0, shape[i]);
      return tmp.subarray(slc);
      }
    vfmav extend_and_broadcast(const shape_t &new_shape, const shape_t &axpos) const
      {
      return vfmav(fmav_info::extend_and_broadcast(new_shape, axpos), *this);
      }
    vfmav extend_and_broadcast(const shape_t &new_shape, size_t firstaxis) const
      {
      return vfmav(fmav_info::extend_and_broadcast(new_shape, firstaxis), *this);
      }
    vfmav transpose(const shape_t &axes) const
      {
      return vfmav(static_cast<const tinfo *>(this)->transpose(axes),
                  *static_cast<const tbuf *>(this));
      }
  };

template<typename T> vfmav<T> subarray
  (const vfmav<T> &arr, const vector<slice> &slices)
  { return arr.subarray(slices); }

template<typename T, size_t ndim> class cmav: public mav_info<ndim>, public cmembuf<T>
  {
  protected:
    template<typename T2, size_t nd2> friend class cmav;
    template<typename T2, size_t nd2> friend class vmav;

    using tinfo = mav_info<ndim>;
    using tbuf = cmembuf<T>;
    using tinfo::shp, tinfo::str;

  public:
    using value_type = T;
    using typename tinfo::shape_t;
    using typename tinfo::stride_t;
    using tbuf::raw, tbuf::data;
    using tinfo::contiguous, tinfo::size, tinfo::idx, tinfo::conformable;

  protected:
    cmav() {}
    cmav(const shape_t &shp_, uninitialized_dummy)
      : tinfo(shp_), tbuf(size(), UNINITIALIZED) {}
    cmav(const shape_t &shp_, PAGE_IN page_in)
      : tinfo(shp_), tbuf(size(), page_in) {}
    cmav(const shape_t &shp_)
      : tinfo(shp_), tbuf(size()) {}
    cmav(const tbuf &buf, const shape_t &shp_, const stride_t &str_)
      : tinfo(shp_, str_), tbuf(buf) {}
    cmav(const tinfo &info, const T *d_, const tbuf &buf)
      : tinfo(info), tbuf(d_, buf) {}
    cmav(const tinfo &info, const tbuf &buf)
      : tinfo(info), tbuf(buf) {}

  public:
    cmav(const T *d_, const shape_t &shp_, const stride_t &str_)
      : tinfo(shp_, str_), tbuf(d_) {}
    cmav(const T *d_, const shape_t &shp_)
      : tinfo(shp_), tbuf(d_) {}
    cmav(const cfmav<T> &inp)
      : tinfo(inp), tbuf(inp) {}
    void assign(const cmav &other)
      {
      mav_info<ndim>::assign(other);
      cmembuf<T>::assign(other);
      }
    operator cfmav<T>() const
      {
      return cfmav<T>(*this, {shp.begin(), shp.end()}, {str.begin(), str.end()});
      }
    // Needed for template tricks.
    cfmav<T> to_fmav() const { return operator cfmav<T>(); }

    template<typename... Ns> const T &operator()(Ns... ns) const
      { return raw(idx(ns...)); }

    template<typename... Ns> void prefetch_r(Ns... ns) const
      { cmembuf<T>::prefetch_r(idx(ns...)); }

    template<size_t nd2> cmav<T,nd2> subarray(const vector<slice> &slices) const
      {
      auto [ninfo, nofs] = tinfo::template subdata<nd2> (slices);
      return cmav<T,nd2> (ninfo, tbuf::data()+nofs, *this);
      }
    template<size_t nd2>
    cmav<T,nd2> extend_and_broadcast(const array<size_t, nd2> &new_shape,
                                     const vector<size_t> &axpos) const
      {
      return {tinfo::template extend_and_broadcast<nd2>(new_shape, axpos), *this};
      }
    template<size_t nd2> cmav<T,nd2>
    extend_and_broadcast(const array<size_t, nd2> &new_shape, size_t firstaxis) const
      {
      return {tinfo::template extend_and_broadcast<nd2>(new_shape, firstaxis), *this};
      }

    static cmav build_uniform(const shape_t &shape, const T &value)
      {
      // Don't do this at home!
      shape_t tshp;
      tshp.fill(1);
      cmav tmp(tshp);
      const_cast<T &>(tmp.raw(0)) = value;
      stride_t nstr;
      nstr.fill(0);
      return cmav(tmp, shape, nstr);
      }
    static cmav build_empty()
      {
      shape_t nshp;
      nshp.fill(0);
      return cmav(static_cast<T *>(nullptr), nshp);
      }
    cmav transpose(const shape_t &axes) const
      {
      return cmav(static_cast<const tinfo *>(this)->transpose(axes),
                 *static_cast<const tbuf *>(this));
      }
    cmav<T, ndim+1> prepend_1() const
      {
      return cmav<T, ndim+1>(static_cast<const tinfo *>(this)->prepend_1(), *static_cast<const tbuf *>(this));
      }
    template<size_t ndim2> cmav<T, ndim2> reinterpret
      (const typename cmav<T, ndim2>::shape_t &newshp,
       const typename cmav<T, ndim2>::stride_t &newstr) const
      {
      return cmav<T, ndim2>(*static_cast<const tbuf *>(this), newshp, newstr);
      }
  };
template<size_t nd2, typename T, size_t ndim> cmav<T,nd2> subarray
  (const cmav<T, ndim> &arr, const vector<slice> &slices)
  { return arr.template subarray<nd2>(slices); }

template<typename T, size_t ndim> class vmav: public cmav<T, ndim>
  {
  protected:
    template<typename T2, size_t nd2> friend class vmav;

    using parent = cmav<T, ndim>;
    using tinfo = mav_info<ndim>;
    using tbuf = cmembuf<T>;
    using tinfo::shp, tinfo::str;

  public:
    using value_type = T;
    using typename tinfo::shape_t;
    using typename tinfo::stride_t;
    using tbuf::data;
    using tinfo::contiguous, tinfo::size, tinfo::idx, tinfo::conformable;

  protected:
    vmav(const tinfo &info, T *d_, const tbuf &buf)
      : parent(info, d_, buf) {}
    vmav(const tinfo &info, const tbuf &buf)
      : parent(info, buf) {}
    vmav(const tbuf &buf, const shape_t &shp_, const stride_t &str_)
      : parent(buf, shp_, str_){}

  public:
    vmav() {}
    vmav(T *d_, const shape_t &shp_, const stride_t &str_)
      : parent(d_, shp_, str_) {}
    vmav(T *d_, const shape_t &shp_)
      : parent(d_, shp_) {}
    vmav(const shape_t &shp_)
      : parent(shp_) {}
    vmav(const shape_t &shp_, uninitialized_dummy)
      : parent(shp_, UNINITIALIZED) {}
    vmav(const shape_t &shp_, PAGE_IN page_in)
      : parent(shp_, page_in) {}
    vmav(const vfmav<T> &inp)
      : parent(inp) {}

    void assign(const vmav &other)
      { parent::assign(other); }
    void unassign()
      { assign(vmav()); }
    using tinfo::swap_axes;
    operator vfmav<T>() const
      {
      return vfmav<T>(*const_cast<tbuf *>(static_cast<const tbuf *>(this)), {shp.begin(), shp.end()}, {str.begin(), str.end()});
      }
    // Needed for template tricks.
    using cmav<T, ndim>::to_fmav;
    vfmav<T> to_fmav() const { return operator vfmav<T>(); }

    template<typename... Ns> T &operator()(Ns... ns) const
      { return const_cast<T &>(parent::operator()(ns...)); }

    using parent::prefetch_r;
    template<typename... Ns> void prefetch_w(Ns... ns) const
      { cmembuf<T>::prefetch_w(idx(ns...)); }

    template<size_t nd2> vmav<T,nd2> subarray(const vector<slice> &slices) const
      {
      auto [ninfo, nofs] = tinfo::template subdata<nd2> (slices);
      return vmav<T,nd2> (ninfo, data()+nofs, *this);
      }

    T *data() const
     { return const_cast<T *>(tbuf::data()); }
    // read access to element #i
    template<typename I> T &raw(I i) const
      { return data()[i]; }

    static vmav build_empty()
      {
      shape_t nshp;
      nshp.fill(0);
      return vmav(static_cast<T *>(nullptr), nshp);
      }

    template<typename... Tinit>
    static vmav build_noncritical(const shape_t &shape, Tinit... init)
      {
      auto shape2 = noncritical_shape(shape, sizeof(T));
      vmav tmp(shape2, init...);
      if (shape2==shape) return tmp;
      vector<slice> slc(ndim);
      for (size_t i=0; i<ndim; ++i) slc[i] = slice(0, shape[i]);
      return tmp.subarray<ndim>(slc);
      }
    vmav transpose(const shape_t &axes) const
      {
      return vmav(static_cast<const tinfo *>(this)->transpose(axes),
                 *static_cast<const tbuf *>(this));
      }
    vmav<T, ndim+1> prepend_1() const
      {
      return vmav<T, ndim+1>(static_cast<const tinfo *>(this)->prepend_1(), *static_cast<const tbuf *>(this));
      }
    template<size_t ndim2> vmav<T, ndim2> reinterpret
      (const typename vmav<T, ndim2>::shape_t &newshp,
       const typename vmav<T, ndim2>::stride_t &newstr) const
      {
      return vmav<T, ndim2>(*static_cast<const tbuf *>(this), newshp, newstr);
      }
  };

template<size_t nd2, typename T, size_t ndim> vmav<T,nd2> subarray
  (const vmav<T, ndim> &arr, const vector<slice> &slices)
  { return arr.template subarray<nd2>(slices); }

#else
/// Optional initialization argument of the allocating array constructors:
/// UNINITIALIZED or PAGE_IN(nthreads). Without one, entries are value-initialized.
template<typename T> concept mav_init
  = same_as<T, uninitialized_dummy> || same_as<T, PAGE_IN>;

// C-contiguous strides for shape \a shp, written to \a str
template<size_t Extent> inline void shape2stride(span<const size_t, Extent> shp, span<ptrdiff_t, Extent> str)
  {
  ptrdiff_t stride=1;
  if constexpr (Extent==std::dynamic_extent)
    {
    MR_assert(shp.size()==str.size(), "dimensions mismatch");
    for (size_t i=shp.size(); i>0; --i)
      {
      str[i-1]=stride;
      stride*=ptrdiff_t(shp[i-1]);
      }
    }
  else
    for (size_t i=Extent; i>0; --i)
      {
      str[i-1]=stride;
      stride*=ptrdiff_t(shp[i-1]);
      }
  }
template<size_t N> inline void shape2stride(const array<size_t, N> &shp,
  array<ptrdiff_t, N> &str)
  {
  [&]<size_t... Is>(index_sequence<Is...>)
    {
    [[maybe_unused]] ptrdiff_t stride=1;
    ((str[N-1-Is]=stride, stride*=ptrdiff_t(shp[N-1-Is])), ...);
    }(make_index_sequence<N>{});
  }

// Number of entries of an array with shape \a shp
inline size_t shape_size(span<const size_t> shp)
// It would be nice to use fold_left here, but this would be the only
// line in the code that requires C++23 at the moment.
#if 1
  { return reduce(shp.begin(), shp.end(), size_t(1), multiplies<>()); }
#else
  { return ranges::fold_left(shp, size_t(1), multiplies<>()); }
#endif
template<size_t N> inline size_t shape_size(const array<size_t, N> &shp)
  {
  return [&]<size_t... Is>(index_sequence<Is...>)
    { return (size_t(1) * ... * shp[Is]); }(make_index_sequence<N>{});
  }

template<size_t Extent> inline bool is_contiguous(span<const size_t, Extent> shp, span<const ptrdiff_t, Extent> str)
  {
  ptrdiff_t stride=1;
  if constexpr (Extent==std::dynamic_extent)
    {
    MR_assert(shp.size()==str.size(), "dimensions mismatch");
    for (size_t i=shp.size(); i>0; --i)
      {
      if ((shp[i-1]!=1) && (str[i-1]!=stride)) return false;
      stride *= ptrdiff_t(shp[i-1]);
      }
    }
  else
    for (size_t i=Extent; i>0; --i)
      {
      if ((shp[i-1]!=1) && (str[i-1]!=stride)) return false;
      stride *= ptrdiff_t(shp[i-1]);
      }
  return true;
  }

// Offset of the entry at multi-index \a ns for strides \a str
template<integral... Ns> inline ptrdiff_t strided_idx(
  [[maybe_unused]] span<const ptrdiff_t> str, Ns... ns)
  {
  ptrdiff_t res=0;
  [[maybe_unused]] size_t dim=0;
  ((res += str[dim++]*ptrdiff_t(ns)), ...);
  return res;
  }

// Strides after inserting the axes of (shp, str) at positions \a axpos of a
// higher-dimensional array; new axes get stride 0. \a new_str must be zeroed.
inline void extend_and_broadcast_info(span<const size_t> shp,
  span<const ptrdiff_t> str, span<const size_t> new_shape,
  span<const size_t> axpos, span<ptrdiff_t> new_str)
  {
  MR_assert(new_shape.size()>=shp.size(), "new shape smaller than original one");
  MR_assert(axpos.size()==shp.size(), "bad axpos size");
  MR_assert(new_str.size()==new_shape.size(), "bad stride size");
  for (size_t i=0; i<shp.size(); ++i)
    {
    MR_assert(axpos[i]<new_shape.size(), "bad axis number");
    MR_assert(shp[i]==new_shape[axpos[i]], "axis length mismatch");
    for (size_t j=0; j<i; ++j)
      MR_assert(axpos[j]!=axpos[i], "repeated axis position");
    new_str[axpos[i]] = str[i];
    }
  }

inline void transpose_info(span<const size_t> shp, span<const ptrdiff_t> str,
  span<const size_t> axes, span<size_t> shp2, span<ptrdiff_t> str2)
  {
  MR_assert(axes.size()==shp.size(), "bad axes length");
  for (size_t i=0; i<axes.size(); ++i)
    {
    MR_assert(axes[i]<shp.size(), "invalid axis number");
    for (size_t j=0; j<i; ++j)
      MR_assert(axes[j]!=axes[i], "repeated axis");
    shp2[i] = shp[axes[i]];
    str2[i] = str[axes[i]];
    }
  }

/// Number of dimensions that remain after applying \a slices
inline size_t subdata_ndim(span<const slice> slices)
  { return size_t(ranges::count_if(slices, [](const slice &x){ return x.beg!=x.end; })); }

// Returns the offset; writes the output shape/stride (sized by the caller)
inline ptrdiff_t subdata_info(span<const size_t> shp, span<const ptrdiff_t> str,
  span<const slice> slices, span<size_t> nshp, span<ptrdiff_t> nstr)
  {
  MR_assert(slices.size()==shp.size(), "incorrect number of slices");
  MR_assert(nshp.size()==subdata_ndim(slices), "bad extent");
  MR_assert(nstr.size()==nshp.size(), "bad extent");
  ptrdiff_t nofs=0;
  for (size_t i=0, i2=0; i<shp.size(); ++i)
    {
    if (shp[i]==0)
      {
      MR_assert((slices[i].beg==0) && (slices[i].end==MAXIDX), "bad subset");
      nshp[i2]=0;
      nstr[i2]=0;
      ++i2;
      }
    else
      {
      MR_assert(slices[i].beg<shp[i], "bad subset");
      nofs+=slices[i].beg*str[i];
      if (slices[i].beg!=slices[i].end)
        {
        auto ext = slices[i].size(shp[i]);
        MR_assert(slices[i].beg+(ext-1)*slices[i].step<shp[i], "bad subset");
        nshp[i2]=ext; nstr[i2]=slices[i].step*str[i];
        ++i2;
        }
      }
    }
  return nofs;
  }

inline constexpr size_t dynamic_rank = dynamic_extent;

// Rank of a shape/stride container
template<typename C> struct rank_of_impl {};
template<typename T, typename A> struct rank_of_impl<vector<T, A>>
  { static constexpr size_t value = dynamic_rank; };
template<template<typename, size_t> typename Tc, typename T, size_t N>
  struct rank_of_impl<Tc<T, N>>
  { static constexpr size_t value = N; };
template<typename C> inline constexpr size_t rank_of = rank_of_impl<C>::value;

// Zero-filled shape/stride container with nd entries
template<typename C> C zeros(size_t nd)
  {
  if constexpr (rank_of<C> == dynamic_rank) return C(nd, 0);
  else
    {
    MR_assert(nd==rank_of<C>, "dimensionality mismatch");
    return C{};
    }
  }


/// Helper class containing shape and stride information of a `mav` object.
template<template<typename, size_t> typename Tcontainer, size_t R> class mav_info_proto
  {
  public:
    static constexpr bool dyn = (R==dynamic_rank);
    static constexpr size_t newR (auto val) { return dyn ? R : val; }
    using shape_t  = conditional_t<dyn, vector<size_t>,    Tcontainer<size_t, R>   >;
    using stride_t = conditional_t<dyn, vector<ptrdiff_t>, Tcontainer<ptrdiff_t, R>>;

  protected:
    shape_t shp;
    stride_t str;
    size_t sz;

    static stride_t shape2stride(const shape_t &shp)
      {
      auto res = zeros<stride_t>(shp.size());
      detail_mav::shape2stride(span<const size_t, R>(shp), span<ptrdiff_t, R>(res));
      return res;
      }

  public:
    /// Constructs an object with all extents and strides set to zero
    /// (one-dimensional for dynamic rank).
    mav_info_proto()
      : shp(zeros<shape_t>(dyn ? 1 : R)), str(zeros<stride_t>(dyn ? 1 : R)), sz(0) {}
    /// Constructs an object with the given shape and stride.
    mav_info_proto(const shape_t &shape_, const stride_t &stride_)
      : shp(shape_), str(stride_), sz(shape_size(shp))
      { MR_assert(shp.size()==str.size(), "dimensions mismatch"); }
    /// Same, taking over the storage of \a shape_ and \a stride_.
    mav_info_proto(shape_t &&shape_, stride_t &&stride_) requires dyn
      : shp(std::move(shape_)), str(std::move(stride_)), sz(shape_size(shp))
      { MR_assert(shp.size()==str.size(), "dimensions mismatch"); }
    /// Constructs an object with the given shape and computes the strides
    /// automatically, assuming a C-contiguous memory layout.
    explicit mav_info_proto(const shape_t &shape_)
      : shp(shape_), str(shape2stride(shp)), sz(shape_size(shp)) {}
    /// Converts between fixed and dynamic rank: implicitly towards dynamic
    /// rank, explicitly (with a runtime check) towards fixed rank.
    template<template<typename, size_t> typename Tc2, size_t R2>
      requires (dyn || (R2==dynamic_rank))
    explicit(!dyn) mav_info_proto(const mav_info_proto<Tc2, R2> &other)
      : shp(zeros<shape_t>(other.ndim())), str(zeros<stride_t>(other.ndim())),
        sz(other.size())
      {
      ranges::copy(other.shape(), shp.begin());
      ranges::copy(other.stride(), str.begin());
      }
    void assign(const mav_info_proto &other)
      {
      shp = other.shp;
      str = other.str;
      sz = other.sz;
      }
    /// Returns the dimensionality of the object.
    size_t constexpr ndim() const { return shp.size(); }
    /// Returns the total number of entries in the object.
    size_t size() const { return sz; }
    /// Returns the shape of the object.
    const shape_t &shape() const { return shp; }
    /// Returns the length along dimension \a i.
    size_t shape(size_t i) const { return shp[i]; }
    /// Returns the strides of the object.
    const stride_t &stride() const { return str; }
    /// Returns the stride along dimension \a i.
    ptrdiff_t stride(size_t i) const { return str[i]; }
    /// Returns true iff the last dimension has stride 1.
    /**  Typically used for optimization purposes. */
    bool last_contiguous() const
      { return ((ndim()==0) || (str.back()==1)); }
    /** Returns true iff the object is C-contiguous, i.e. if the stride of the
     *  last dimension is 1, the stride for the next-to-last dimension is the
     *  shape of the last dimension etc. */
    bool contiguous() const
      { return is_contiguous(span<const size_t, R>(shp), span<const ptrdiff_t, R>(str)); }
    /// Returns true iff this->shape and \a other.shape match.
    bool conformable(const mav_info_proto &other) const
      { return shp==other.shp; }
    /// Returns true iff this->shape and \a other match.
    bool conformable(const shape_t &other) const
      { return shp==other; }
    /// Returns the one-dimensional index of an entry from the given
    /// multi-dimensional index tuple, taking strides into account.
    template<integral... Ns> ptrdiff_t idx(Ns... ns) const
      {
      if constexpr (dyn)
        MR_assert(ndim()==sizeof...(ns), "incorrect number of indices");
      else
        static_assert(R==sizeof...(ns), "incorrect number of indices");
      return strided_idx(str, ns...);
      }
    ptrdiff_t idx(const shape_t &ns) const
      { return idxval(ns.begin(), ns.end()); }
    template<random_access_iterator RAiter> ptrdiff_t idxval(RAiter beg, RAiter end) const
      {
      MR_assert(ndim()==size_t(end-beg), "incorrect number of indices");
      ptrdiff_t res = 0;
      for (size_t i=0; i<ndim(); ++i, ++beg) res += str[i]* ptrdiff_t(*beg);
      return res;
      }
    /// Returns the common broadcast shape of *this and \a shp2
    shape_t bcast_shape(const shape_t &shp2) const requires dyn
      {
      shape_t res(max(shp.size(), shp2.size()), 1);
      for (size_t i=0; i<shp.size(); ++i)
        res[i+res.size()-shp.size()] = shp[i];
      for (size_t i=0; i<shp2.size(); ++i)
        {
        size_t i2 = i+res.size()-shp2.size();
        if (res[i2]==1)
          res[i2] = shp2[i];
        else
          MR_assert((res[i2]==shp2[i])||(shp2[i]==1),
            "arrays cannot be broadcast together");
        }
      return res;
      }
    void bcast_to_shape(const shape_t &shp2) requires dyn
      {
      MR_assert(shp2.size()>=shp.size(), "cannot reduce dimensionality");
      stride_t newstr(shp2.size(), 0);
      for (size_t i=0; i<shp.size(); ++i)
        {
        size_t i2 = i+shp2.size()-shp.size();
        if (shp[i]!=1)
          {
          MR_assert(shp[i]==shp2[i2], "arrays cannot be broadcast together");
          newstr[i2] = str[i];
          }
        }
      shp = shp2;
      str = newstr;
      sz = shape_size(shp);
      }

    void swap_axes(size_t ax0, size_t ax1)
      {
      MR_assert(ax0<ndim() && ax1<ndim(), "bad axes");
      if (ax0==ax1) return;
      swap(shp[ax0], shp[ax1]);
      swap(str[ax0], str[ax1]);
      }

    /// Inserts the axes of *this at positions \a axpos of \a new_shape;
    /// the other axes get stride 0. The result has the rank of \a new_shape.
    template<typename Tshp> [[nodiscard]] auto extend_and_broadcast
      (const Tshp &new_shape, const vector<size_t> &axpos) const
      {
      using res_t = mav_info_proto<Tcontainer, rank_of<Tshp>>;
      static_assert(dyn || res_t::dyn || (rank_of<Tshp> >= R),
        "new shape smaller than original one");
      auto new_stride = zeros<typename res_t::stride_t>(new_shape.size());
      extend_and_broadcast_info(shp, str, new_shape, axpos, new_stride);
      return res_t(new_shape, new_stride);
      }
    template<typename Tshp> [[nodiscard]] auto extend_and_broadcast
      (const Tshp &new_shape, size_t firstaxis) const
      {
      vector<size_t> axpos(ndim());
      std::iota(axpos.begin(), axpos.end(), firstaxis);
      return extend_and_broadcast(new_shape, axpos);
      }
    [[nodiscard]] mav_info_proto transpose(const shape_t &axes) const
      {
      auto shp2 = zeros<shape_t>(ndim());
      auto str2 = zeros<stride_t>(ndim());
      transpose_info(shp, str, axes, shp2, str2);
      return mav_info_proto(shp2, str2);
      }
    [[nodiscard]] auto prepend_1() const
      {
      using res_t = mav_info_proto<Tcontainer, newR(R+1)>;
      auto newshp = zeros<typename res_t::shape_t>(ndim()+1);
      auto newstr = zeros<typename res_t::stride_t>(ndim()+1);
      newshp[0] = 1;
      ranges::copy(shp, newshp.begin()+1);
      ranges::copy(str, newstr.begin()+1);
      return res_t(newshp, newstr);
      }

  protected:
    // Info and offset of the sub-array described by \a slices; the result
    // has rank \a nd2.
    template<size_t nd2=dynamic_rank> auto subdata(span<const slice> slices) const
      {
      using res_t = mav_info_proto<Tcontainer, nd2>;
      auto nd = subdata_ndim(slices);
      auto nshp = zeros<typename res_t::shape_t>(nd);
      auto nstr = zeros<typename res_t::stride_t>(nd);
      auto nofs = subdata_info(shp, str, slices, nshp, nstr);
      return make_tuple(res_t(std::move(nshp), std::move(nstr)), nofs);
      }
  };

template<size_t R> using mav_info = mav_info_proto<std::array, R>;
/// Helper class containing shape and stride information of an `fmav` object
using fmav_info = mav_info<dynamic_rank>;

/// Read-only view of an array with \a R dimensions (or a runtime number of
/// dimensions if R==dynamic_rank, see cfmav). Memory is reference-counted,
/// unless it is externally owned.
template<typename T, size_t R> class cmav: public mav_info<R>, public cmembuf<T>
  {
  protected:
    template<typename T2, size_t R2> friend class cmav;
    template<typename T2, size_t R2> friend class vmav;

    using tinfo = mav_info<R>;
    using tbuf = cmembuf<T>;
    using tinfo::shp, tinfo::str, tinfo::dyn, tinfo::newR;

    // NOTE: assert_compactness is false for a fully reversed contiguous array.
    void assert_compactness() const
      {
      ptrdiff_t ofs=0;
      for (size_t i=0; i<ndim(); ++i)
        ofs += (ptrdiff_t(shp[i])-1)*str[i];
      MR_assert(ofs+1==ptrdiff_t(size()), "array is not compact");
      }

  public:
    using typename tinfo::shape_t;
    using typename tinfo::stride_t;
    using tbuf::raw, tbuf::data;
    using element_type = const T;
    using value_type = T;
    using tinfo::ndim, tinfo::contiguous, tinfo::size, tinfo::idx, tinfo::idxval,
          tinfo::conformable;

  protected:
    explicit cmav(const shape_t &shp_)
      : tinfo(shp_), tbuf(size()) {}
    cmav(const shape_t &shp_, uninitialized_dummy)
      : tinfo(shp_), tbuf(size(), UNINITIALIZED) {}
    cmav(const shape_t &shp_, PAGE_IN page_in)
      : tinfo(shp_), tbuf(size(), page_in) {}
    cmav(const shape_t &shp_, const stride_t &str_, uninitialized_dummy)
      : tinfo(shp_, str_), tbuf(size(), UNINITIALIZED)
      { assert_compactness(); }
    cmav(const shape_t &shp_, const stride_t &str_, PAGE_IN page_in)
      : tinfo(shp_, str_), tbuf(size(), page_in)
      { assert_compactness(); }
    cmav(const tinfo &info, const tbuf &buf)
      : tinfo(info), tbuf(buf) {}
    cmav(const tinfo &info, const T *d_, const tbuf &buf)
      : tinfo(info), tbuf(d_, buf) {}
    cmav(tinfo &&info, const T *d_, const tbuf &buf)
      : tinfo(std::move(info)), tbuf(d_, buf) {}

  public:
    cmav() {}
    cmav(const T *d_, const shape_t &shp_, const stride_t &str_)
      : tinfo(shp_, str_), tbuf(d_) {}
    cmav(const T *d_, const shape_t &shp_)
      : tinfo(shp_), tbuf(d_) {}
    cmav(const T *d_, const tinfo &info)
      : tinfo(info), tbuf(d_) {}
    /// Shares the memory of \a buf, with the given shape and strides.
    cmav(const tbuf &buf, const shape_t &shp_, const stride_t &str_)
      : tinfo(shp_, str_), tbuf(buf) {}
    /// Converts between fixed and dynamic rank: implicitly towards dynamic
    /// rank, explicitly (with a runtime check) towards fixed rank.
    template<size_t R2> requires ((R2!=R) && (dyn || (R2==dynamic_rank)))
    explicit(!dyn) cmav(const cmav<T, R2> &other)
      : tinfo(other), tbuf(other) {}

    // no-op. Needed for template tricks.
    cmav<T, dynamic_rank> to_fmav() const { return *this; }

    void assign(const cmav &other)
      {
      tinfo::assign(other);
      tbuf::assign(other);
      }

    /// Returns the data entry at the given set of indices.
    template<integral... Ns> const T &operator()(Ns... ns) const
      { return raw(idx(ns...)); }
    const T &operator()(const shape_t &ns) const
      { return raw(idx(ns)); }
    template<random_access_iterator RAiter> const T& val(RAiter beg, RAiter end) const
      { return raw(idxval(beg, end)); }

    template<integral... Ns> void prefetch_r(Ns... ns) const
      { tbuf::prefetch_r(idx(ns...)); }
    void prefetch_r(const shape_t &ns) const
      { tbuf::prefetch_r(idx(ns)); }

    /// View of the sub-array described by \a slices, with rank \a nd2.
    /// Meant for slice lists whose length is only known at runtime; if length
    /// is known at compile time, prefer sub().
    template<size_t nd2=dynamic_rank> cmav<T, nd2> subarray(const vector<slice> &slices) const
      {
      auto [ninfo, nofs] = tinfo::template subdata<nd2>(slices);
      return {std::move(ninfo), data()+nofs, *this};
      }
    /// View of a sub-array, in the style of std::submdspan: an integer
    /// selects one index and drops the axis, a slice keeps the axis
    /// (slice() keeps all of it). For fixed rank, the result rank is
    /// computed at compile time; for dynamic rank, it stays dynamic.
    template<typename... S> requires (((integral<S> || same_as<S, slice>) && ...)
      && (dyn || (sizeof...(S)==R)))
    auto sub(S... s) const
      {
      constexpr size_t nd2 = newR((size_t(!integral<S>) + ... + 0));
      const array<slice, sizeof...(S)> slc{slice(s)...};
      auto [ninfo, nofs] = tinfo::template subdata<nd2>(slc);
      return cmav<T, nd2>(std::move(ninfo), data()+nofs, *this);
      }
    /// The result has the rank of \a new_shape.
    template<typename Tshp> [[nodiscard]] cmav<T, rank_of<Tshp>> extend_and_broadcast
      (const Tshp &new_shape, const vector<size_t> &axpos) const
      { return {tinfo::extend_and_broadcast(new_shape, axpos), *this}; }
    template<typename Tshp> [[nodiscard]] cmav<T, rank_of<Tshp>> extend_and_broadcast
      (const Tshp &new_shape, size_t firstaxis) const
      { return {tinfo::extend_and_broadcast(new_shape, firstaxis), *this}; }

    static cmav build_uniform(const shape_t &shape, const T &value)
      {
      // one-element buffer, broadcast to the full shape via zero strides
      auto tshp = zeros<shape_t>(shape.size());
      ranges::fill(tshp, 1);
      cmav tmp(tshp);
      const_cast<T &>(tmp.raw(0)) = value;
      return cmav(tmp, shape, zeros<stride_t>(shape.size()));
      }
    static cmav build_empty() requires (!dyn)
      { return cmav(static_cast<T *>(nullptr), shape_t{}); }
    [[nodiscard]] cmav transpose(const shape_t &axes) const
      { return cmav(tinfo::transpose(axes), *this); }
    [[nodiscard]] cmav<T, newR(R+1)> prepend_1() const
      { return {tinfo::prepend_1(), *this}; }
    template<size_t R2> cmav<T, R2> reinterpret
      (const typename cmav<T, R2>::shape_t &newshp,
       const typename cmav<T, R2>::stride_t &newstr) const
      { return cmav<T, R2>(*this, newshp, newstr); }
  };

/// Read-only view of an array with a runtime number of dimensions
template<typename T> using cfmav = cmav<T, dynamic_rank>;
template<typename T> cfmav<T> subarray
  (const cfmav<T> &arr, const vector<slice> &slices)
  { return arr.subarray(slices); }
template<size_t nd2, typename T, size_t ndim> cmav<T,nd2> subarray
  (const cmav<T, ndim> &arr, const vector<slice> &slices)
  { return arr.template subarray<nd2>(slices); }

/// Writable view of an array, see cmav.
template<typename T, size_t R> class vmav: public cmav<T, R>
  {
  protected:
    template<typename T2, size_t R2> friend class vmav;

    using parent = cmav<T, R>;
    using tinfo = mav_info<R>;
    using tbuf = cmembuf<T>;
    using tinfo::dyn, tinfo::newR, tinfo::idx, tinfo::idxval;

  public:
    using typename tinfo::shape_t;
    using tinfo::ndim;
    using typename tinfo::stride_t;
    using element_type = T;
    using value_type = T;

  protected:
    vmav(const tinfo &info, T *d_, const tbuf &buf)
      : parent(info, d_, buf) {}
    vmav(tinfo &&info, T *d_, const tbuf &buf)
      : parent(std::move(info), d_, buf) {}
    vmav(const tinfo &info, const tbuf &buf)
      : parent(info, buf) {}
    vmav(const tbuf &buf, const shape_t &shp_, const stride_t &str_)
      : parent(buf, shp_, str_) {}

  public:
    vmav() {}
    vmav(T *d_, const shape_t &shp_, const stride_t &str_)
      : parent(d_, shp_, str_) {}
    vmav(T *d_, const shape_t &shp_)
      : parent(d_, shp_) {}
    vmav(T *d_, const tinfo &info)
      : parent(d_, info) {}
    explicit vmav(const shape_t &shp_)
      : parent(shp_) {}
    vmav(const shape_t &shp_, uninitialized_dummy)
      : parent(shp_, UNINITIALIZED) {}
    vmav(const shape_t &shp_, PAGE_IN page_in)
      : parent(shp_, page_in) {}
    vmav(const shape_t &shp_, const stride_t &str_, uninitialized_dummy)
      : parent(shp_, str_, UNINITIALIZED) {}
    vmav(const shape_t &shp_, const stride_t &str_, PAGE_IN page_in)
      : parent(shp_, str_, page_in) {}
    /// Shares the data of \a other, with a new shape and strides.
    vmav(const vmav &other, const shape_t &shp_, const stride_t &str_)
      : parent(other, shp_, str_) {}
    /// Converts between fixed and dynamic rank: implicitly towards dynamic
    /// rank, explicitly (with a runtime check) towards fixed rank.
    template<size_t R2> requires ((R2!=R) && (dyn || (R2==dynamic_rank)))
    explicit(!dyn) vmav(const vmav<T, R2> &other)
      : parent(other) {}

    void assign(const vmav &other)
      { parent::assign(other); }
    void unassign()
      { assign(vmav()); }
    // Needed for template tricks.
    vmav<T, dynamic_rank> to_fmav() const { return *this; }

    template<integral... Ns> T &operator()(Ns... ns) const
      { return raw(idx(ns...)); }
    T &operator()(const shape_t &ns) const
      { return raw(idx(ns)); }
    template<random_access_iterator RAiter> T &val(RAiter beg, RAiter end) const
      { return raw(idxval(beg, end)); }

    using parent::prefetch_r;
    template<integral... Ns> void prefetch_w(Ns... ns) const
      { tbuf::prefetch_w(idx(ns...)); }
    void prefetch_w(const shape_t &ns) const
      { tbuf::prefetch_w(idx(ns)); }

    /// View of the sub-array described by \a slices, with rank \a nd2.
    template<size_t nd2=dynamic_rank> vmav<T, nd2> subarray(const vector<slice> &slices) const
      {
      auto [ninfo, nofs] = tinfo::template subdata<nd2>(slices);
      return {std::move(ninfo), data()+nofs, *this};
      }
    /// Writable counterpart of cmav::sub().
    template<typename... S> requires (((integral<S> || same_as<S, slice>) && ...)
      && (dyn || (sizeof...(S)==R)))
    auto sub(S... s) const
      {
      constexpr size_t nd2 = newR((size_t(!integral<S>) + ... + 0));
      const array<slice, sizeof...(S)> slc{slice(s)...};
      auto [ninfo, nofs] = tinfo::template subdata<nd2>(slc);
      return vmav<T, nd2>(std::move(ninfo), data()+nofs, *this);
      }

    T *data() const
     { return tbuf::ptr.get(); }
    // read access to element #i
    template<integral I> T &raw(I i) const
      { return data()[i]; }

    static vmav build_empty() requires (!dyn)
      { return vmav(static_cast<T *>(nullptr), shape_t{}); }

    /** Returns a writable array with the specified shape.
     *  The strides are chosen in such a way that critical strides (multiples
     *  of 4096 bytes) along any dimension are avoided, by enlarging the
     *  allocated memory slightly if necessary.
     *  \a init is forwarded to the constructor (e.g., UNINITIALIZED or
     *  PAGE_IN). Without it, the array data is default-initialized. */
    template<mav_init... Tinit> requires (sizeof...(Tinit)<=1)
    static vmav build_noncritical(const shape_t &shape, Tinit... init)
      {
      auto shape2 = noncritical_shape(shape, sizeof(T));
      vmav tmp(shape2, init...);
      if (shape2==shape) return tmp;
      vector<slice> slc(shape.size());
      for (size_t i=0; i<shape.size(); ++i) slc[i] = slice(0, shape[i]);
      return tmp.template subarray<R>(slc);
      }
    // extend_and_broadcast() is inherited from cmav: the result is read-only,
    // since broadcast axes (stride 0) let many indices share one entry.
    [[nodiscard]] vmav transpose(const shape_t &axes) const
      { return vmav(tinfo::transpose(axes), *this); }
    [[nodiscard]] vmav<T, newR(R+1)> prepend_1() const
      { return {tinfo::prepend_1(), *this}; }
    template<size_t R2> vmav<T, R2> reinterpret
      (const typename vmav<T, R2>::shape_t &newshp,
       const typename vmav<T, R2>::stride_t &newstr) const
      { return vmav<T, R2>(*this, newshp, newstr); }
  };

/// Writable view of an array with a runtime number of dimensions
template<typename T> using vfmav = vmav<T, dynamic_rank>;

template<typename T> vfmav<T> subarray
  (const vfmav<T> &arr, const vector<slice> &slices)
  { return arr.subarray(slices); }
template<size_t nd2, typename T, size_t ndim> vmav<T,nd2> subarray
  (const vmav<T, ndim> &arr, const vector<slice> &slices)
  { return arr.template subarray<nd2>(slices); }
#endif

// various operations involving fmav objects of the same shape -- experimental

DUCC0_NOINLINE tuple<fmav_info::shape_t, vector<fmav_info::stride_t>, size_t, size_t>
  multiprep(const vector<fmav_info> &info, const vector<size_t> &tsizes);
DUCC0_NOINLINE tuple<fmav_info::shape_t, vector<fmav_info::stride_t>>
  multiprep(const vector<fmav_info> &info);

template<typename... Ts, typename Func>
inline auto tuple_transform(tuple<Ts...> const& inputs, Func &&func)
  {
  return apply([&](auto &&... a)
    { return tuple<invoke_result_t<Func, Ts>...>{func(a)...}; }, inputs);
  }

template<typename Ttuple, typename Func>
inline void tuple_for_each(Ttuple &tpl, Func &&func)
  { apply([&](auto &... a){ (func(a), ...); }, tpl); }

template<typename Ttuple, typename Func>
inline void tuple_for_each_idx(Ttuple &tpl, Func &&func)
  { apply([&](auto &... a){ size_t i=0; (func(a, i++), ...); }, tpl); }

template<typename Ttuple> inline auto to_ref (const Ttuple &tuple)
  { return tuple_transform(tuple, [](auto &&ptr) -> auto & { return *ptr; }); }


template<typename Ttuple> inline void advance_contiguous (Ttuple &ptrs)
  { tuple_for_each(ptrs, [](auto &&ptr) { ++ptr; }); }
template<typename Ttuple, size_t N> inline void advance (Ttuple &ptrs,
  const array<ptrdiff_t, N> &str)
  {
  tuple_for_each_idx(ptrs, [&str](auto &&ptr, size_t idx)
                     { ptr += str[idx]; });
  }
template<typename Ttuple> inline void advance_by_n (Ttuple &ptrs,
  const vector<vector<ptrdiff_t>> &str, size_t idim, size_t n)
  {
  tuple_for_each_idx(ptrs, [idim,n,&str](auto &&ptr, size_t idx)
                     { ptr += n*str[idx][idim]; });
  }
template<typename Ttuple> inline Ttuple update_pointers (Ttuple ptrs,
  const vector<vector<ptrdiff_t>> &str, size_t idim, size_t i)
  {
  advance_by_n(ptrs, str, idim, i);
  return ptrs;
  }

template<typename Ttuple> inline auto get_strides
  (const vector<vector<ptrdiff_t>> &str, size_t idim)
  {
  array<ptrdiff_t, tuple_size_v<Ttuple>> res;
  for (size_t i=0; i<res.size(); ++i)
    res[i] = str[i][idim];
  return res;
  }

// Multithreaded mav_apply (and its variants) distribute the work along axis 0
// by default. If axis 0 is too short for a balanced static distribution among
// the threads, the combined index range of as many leading axes as necessary is
// distributed instead (definitely excluding blocks). The busiest thread is at
// most a factor of (BALANCE_FACTOR+1)/BALANCE_FACTOR slower than a perfectly
// balanced distribution (12.5% for the value 8). Larger values balance better,
// but split the work into shorter pieces increasing per-piece overhead.
inline constexpr size_t BALANCE_FACTOR=8;
inline size_t parallel_naxes(const vector<size_t> &shp, size_t nthreads,
  size_t block0)
  {
  size_t nmax = shp.size() - ((block0!=0) ? 1 : 0);
  size_t naxes=1, nwork=shp[0];
  while ((naxes<nmax) && (nwork<BALANCE_FACTOR*nthreads))
    nwork *= shp[naxes++];
  return naxes;
  }
inline size_t leading_size(const vector<size_t> &shp, size_t naxes)
  {
  size_t res=1;
  for (size_t i=0; i<naxes; ++i)
    res *= shp[i];
  return res;
  }
// Counterpart to parallel_naxes(). Calls func() for all parts of the iteration
// space that belong to the work items [lo; hi) of the index range that has been
// combined by parallel_naxes.
template<typename Ttuple, typename Func>
  inline void for_each_work_chunk(const vector<size_t> &shp,
    const vector<vector<ptrdiff_t>> &str, const Ttuple &ptrs, size_t naxes,
    size_t lo, size_t hi, Func &&func)
  {
  size_t idim = naxes-1;
  auto locshp(shp);
  vector<size_t> pos(naxes);
  while (lo<hi)
    {
    auto locptrs(ptrs);
    for (size_t i=naxes, rest=lo; i>0; --i)
      {
      pos[i-1] = rest%shp[i-1];
      rest /= shp[i-1];
      advance_by_n(locptrs, str, i-1, pos[i-1]);
      }
    size_t n=min(hi-lo, shp[idim]-pos[idim]);
    locshp[idim] = n;
    func(idim, locshp, locptrs);
    lo += n;
    }
  }

template<typename ReduceType, typename Ttuple, typename Func>
  DUCC0_NOINLINE ReduceType applyReduceHelper_block(size_t idim,
    const vector<size_t> &shp, const vector<vector<ptrdiff_t>> &str,
    size_t bsi, size_t bsj, const Ttuple &ptrs, Func &&func)
  {
  ReduceType rt;
  auto leni=shp[idim], lenj=shp[idim+1];
  size_t nbi = (leni+bsi-1)/bsi;
  size_t nbj = (lenj+bsj-1)/bsj;
  const auto stri = get_strides<Ttuple>(str, idim),
             strj = get_strides<Ttuple>(str, idim+1);
  for (size_t bi=0; bi<nbi; ++bi)
    for (size_t bj=0; bj<nbj; ++bj)
      {
      auto locptrs(ptrs);
      advance_by_n(locptrs, str, idim, bi*bsi);
      advance_by_n(locptrs, str, idim+1, bj*bsj);
      for (size_t i=bi*bsi; i<min(leni, (bi+1)*bsi); ++i, advance(locptrs, stri))
        {
        auto locptrs2(locptrs);
        for (size_t j=bj*bsj; j<min(lenj, (bj+1)*bsj); ++j, advance(locptrs2, strj))
          rt.reduceWith(apply(func, to_ref(locptrs2)));
        }
      }
  return rt;
  }
template<typename ReduceType, typename Ttuple, typename Func>
  inline ReduceType applyReduceHelper_leaf(size_t idim, size_t len,
    const vector<vector<ptrdiff_t>> &str, const Ttuple &ptrs, Func &&func,
    bool last_contiguous)
  {
  ReduceType rt;
  auto locptrs(ptrs);
  if (last_contiguous)
    for (size_t i=0; i<len; ++i, advance_contiguous(locptrs))
      rt.reduceWith(apply(func, to_ref(locptrs)));
  else
    {
    const auto locstr = get_strides<Ttuple>(str, idim);
    for (size_t i=0; i<len; ++i, advance(locptrs, locstr))
      rt.reduceWith(apply(func, to_ref(locptrs)));
    }
  return rt;
  }
template<typename ReduceType, typename Ttuple, typename Func>
  DUCC0_NOINLINE ReduceType applyReduceHelper(size_t idim, const vector<size_t> &shp,
    const vector<vector<ptrdiff_t>> &str, size_t block0, size_t block1,
    const Ttuple &ptrs, Func &&func, bool last_contiguous)
  {
  auto len = shp[idim];
  ReduceType rt;
  if ((idim+2==shp.size()) && (block0!=0))  // we should do blocking
    rt.reduceWith(applyReduceHelper_block<ReduceType>(idim, shp, str,
      block0, block1, ptrs, func));
  else if (idim+2==shp.size())  // avoid a function call for every short row
    {
    auto locptrs(ptrs);
    const auto locstr = get_strides<Ttuple>(str, idim);
    for (size_t i=0; i<len; ++i, advance(locptrs, locstr))
      rt.reduceWith(applyReduceHelper_leaf<ReduceType>(idim+1, shp[idim+1],
        str, locptrs, func, last_contiguous));
    }
  else if (idim+1<shp.size())
    for (size_t i=0; i<len; ++i)
      rt.reduceWith(applyReduceHelper<ReduceType>(idim+1, shp, str, block0,
        block1, update_pointers(ptrs, str, idim, i), func, last_contiguous));
  else
    return applyReduceHelper_leaf<ReduceType>(idim, len, str, ptrs, func,
      last_contiguous);
  return rt;
  }
template<typename ReduceType, typename Func, typename Ttuple>
  inline ReduceType applyReduceHelper(const vector<size_t> &shp,
    const vector<vector<ptrdiff_t>> &str, size_t block0, size_t block1,
    const Ttuple &ptrs, Func &&func, size_t nthreads, bool last_contiguous)
  {
  ReduceType rt;
  if (shp.size()==0)
    rt.reduceWith(apply(std::forward<Func>(func), to_ref(ptrs)));
  else if (nthreads==1)
    rt.reduceWith(applyReduceHelper<ReduceType>(0, shp, str, block0, block1,
      ptrs, std::forward<Func>(func), last_contiguous));
  else
    {
    Mutex mut;
    size_t naxes = parallel_naxes(shp, adjust_nthreads(nthreads), block0);
    execParallel(leading_size(shp, naxes), nthreads, [&](size_t lo, size_t hi)
      {
      ReduceType local_rt;
      for_each_work_chunk(shp, str, ptrs, naxes, lo, hi,
        [&](size_t idim, const vector<size_t> &locshp, const Ttuple &locptrs)
        {
        local_rt.reduceWith(applyReduceHelper<ReduceType>(idim, locshp, str,
          block0, block1, locptrs, func, last_contiguous));
        });
      {
      LockGuard lock(mut);
      rt.reduceWith(local_rt);
      }
      });
    }
  return rt;
  }

template<typename ReduceType, typename Func, typename... Targs>
  ReduceType mav_apply_reduce(Func &&func, size_t nthreads, const Targs &... args)
  {
  vector<fmav_info> infos;  // not from {args...}: that would copy all infos
  infos.reserve(sizeof...(args));
  (infos.emplace_back(args), ...);
  auto [shp, str, block0, block1] = multiprep(infos,
    {sizeof(typename Targs::value_type)...});
  bool last_contiguous = true;
  if (shp.size()>0)
    for (const auto &s:str)
      last_contiguous &= (s.back()==1);

  return applyReduceHelper<ReduceType>(shp, str, block0, block1,
    make_tuple(args.data()...), std::forward<Func>(func), nthreads,
    last_contiguous);
  }

struct NoReduction { void reduceWith(NoReduction) {} };
template<typename Func, typename... Targs>
  void mav_apply(Func &&func, size_t nthreads, const Targs &... args)
  {
  mav_apply_reduce<NoReduction>([&func](auto &... refs)
    { func(refs...); return NoReduction(); }, nthreads, args...);
  }


template<typename T, size_t ndim> class mavref
  {
  private:
    const mav_info<ndim> &info;
    T *d;

  public:
    using shape_t = typename mav_info<ndim>::shape_t;
    using stride_t = typename mav_info<ndim>::stride_t;
    using element_type = T;
    using value_type = remove_cv_t<T>;
    mavref(const mav_info<ndim> &info_, T *d_) : info(info_), d(d_) {}
    template<DUCC0_INTEGRAL... Ns> T &operator()(Ns... ns) const
      { return d[info.idx(ns...)]; }
    /// Returns the total number of entries in the object.
    size_t size() const { return info.size(); }
    /// Returns the shape of the object.
    const shape_t &shape() const { return info.shape(); }
    /// Returns the length along dimension \a i.
    size_t shape(size_t i) const { return info.shape(i); }
    /// Returns the strides of the object.
    const stride_t &stride() const { return info.stride(); }
    /// Returns the stride along dimension \a i.
    ptrdiff_t stride(size_t i) const { return info.stride(i); }
    /// Returns true iff the last dimension has stride 1.
    /**  Typically used for optimization purposes. */
    bool last_contiguous() const
      { return info.last_contiguous(); }
    /** Returns true iff the object is C-contiguous, i.e. if the stride of the
     *  last dimension is 1, the stride for the next-to-last dimension is the
     *  shape of the last dimension etc. */
    bool contiguous() const
      { return info.contiguous(); }
    /// Returns true iff this->shape and \a other.shape match.
    bool conformable(const mavref &other) const
      { return shape()==other.shape(); }
  };

template<typename T, size_t ndim>
  mavref<T, ndim> make_mavref(const mav_info<ndim> &info_, T *d_)
  { return mavref<T, ndim>(info_, d_); }

template<typename Tptrs, typename Tinfos>
  auto make_mavrefs(const Tptrs &ptrs, const Tinfos &infos)
  {
  return [&]<size_t... Is>(index_sequence<Is...>)
    { return make_tuple(make_mavref(get<Is>(infos), get<Is>(ptrs))...); }
    (make_index_sequence<tuple_size_v<Tptrs>>{});
  }

template<size_t ndim> auto make_infos(const fmav_info &info)
  {
  if constexpr(ndim>0)
    MR_assert(ndim<=info.ndim(), "bad dimensionality");
  auto iterdim = info.ndim()-ndim;
  fmav_info fout({info.shape().begin(),info.shape().begin()+iterdim},
                 {info.stride().begin(),info.stride().begin()+iterdim});

  typename mav_info<ndim>::shape_t shp;
  typename mav_info<ndim>::stride_t str;
  if constexpr (ndim>0)  // just to silence compiler warnings
    for (size_t i=0; i<ndim; ++i)
      {
      shp[i] = info.shape(iterdim+i);
      str[i] = info.stride(iterdim+i);
      }
  mav_info<ndim> iout(shp, str);
  return make_tuple(fout, iout);
  }

template<typename Tptrs, typename Tinfos, typename Func>
  DUCC0_NOINLINE void flexible_mav_applyHelper(size_t idim, const vector<size_t> &shp,
    const vector<vector<ptrdiff_t>> &str, const Tptrs &ptrs,
    const Tinfos &infos, Func &&func)
  {
  auto len = shp[idim];
  auto locptrs(ptrs);
  const auto locstr = get_strides<Tptrs>(str, idim);
  if (idim+1<shp.size())
    for (size_t i=0; i<len; ++i, advance(locptrs, locstr))
      flexible_mav_applyHelper(idim+1, shp, str, locptrs, infos, func);
  else
    for (size_t i=0; i<len; ++i, advance(locptrs, locstr))
      apply(func, make_mavrefs(locptrs, infos));
  }
template<typename Tptrs, typename Tinfos, typename Func>
  DUCC0_NOINLINE void flexible_mav_applyHelper(const vector<size_t> &shp,
    const vector<vector<ptrdiff_t>> &str, const Tptrs &ptrs,
    const Tinfos &infos, Func &&func, size_t nthreads)
  {
  if (shp.size()==0)
    apply(func, make_mavrefs(ptrs, infos));
  else if (nthreads==1)
    flexible_mav_applyHelper(0, shp, str, ptrs, infos, std::forward<Func>(func));
  else
    {
    size_t naxes = parallel_naxes(shp, adjust_nthreads(nthreads), 0);
    execParallel(leading_size(shp, naxes), nthreads, [&](size_t lo, size_t hi)
      {
      for_each_work_chunk(shp, str, ptrs, naxes, lo, hi,
        [&](size_t idim, const vector<size_t> &locshp, const Tptrs &locptrs)
        { flexible_mav_applyHelper(idim, locshp, str, locptrs, infos, func); });
      });
    }
  }

template<size_t... nds, typename Func, typename... Targs>
  void flexible_mav_apply(Func &&func, size_t nthreads, const Targs &... args)
  {
  static_assert(sizeof...(nds)==sizeof...(Targs),
    "need exactly one dimensionality per array argument");
  auto fullinfos = make_tuple(make_infos<nds>(fmav_info(args))...);
  auto [shp, str] = apply([](const auto &... fi)
    { return multiprep({get<0>(fi)...}); }, fullinfos);
  auto infos = tuple_transform(fullinfos, [](const auto &fi)
    { return get<1>(fi); });
  flexible_mav_applyHelper(shp, str, make_tuple(args.data()...), infos,
    std::forward<Func>(func), nthreads);
  }

}

using detail_mav::UNINITIALIZED;
using detail_mav::PAGE_IN;
using detail_mav::page_in_memory;
using detail_mav::fmav_info;
using detail_mav::mav_info;
//using detail_mav::dynamic_rank;
using detail_mav::slice;
using detail_mav::MAXIDX;
using detail_mav::cfmav;
using detail_mav::vfmav;
using detail_mav::cmav;
using detail_mav::vmav;
using detail_mav::subarray;
using detail_mav::mav_apply;
using detail_mav::mav_apply_reduce;
using detail_mav::flexible_mav_apply;
}

#endif
