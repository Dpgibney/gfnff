!================================================================================!
! This file is part of gfnff.
!
! Copyright (C) 2023 Philipp Pracht
!
! gfnff is free software: you can redistribute it and/or modify it under
! the terms of the GNU Lesser General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.
!
! gfnff is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
! GNU Lesser General Public License for more details.
!
! You should have received a copy of the GNU Lesser General Public License
! along with gfnff. If not, see <https://www.gnu.org/licenses/>.
!--------------------------------------------------------------------------------!
!> The original (unmodified) source code can be found under the GNU LGPL 3.0 license
!> Copyright (C) 2019-2020 Sebastian Ehlert, Sebastian Spicher, Stefan Grimme
!> at https://github.com/grimme-lab/xtb
!================================================================================!
module gfnff_cn
  use iso_fortran_env,only:wp => real64
  use gfnff_data_types,only:TGFFData
  use gfnff_vecmath,only:gfnff_vexp,gfnff_verf
  implicit none
  private
  public :: gfnff_dlogcoord
  public :: gfnff_logcn
  public :: gfnff_logcn_grad

  !> pairs beyond r = rfar*r0 are left out of the CN gradient (see gfnff_logcn_grad)
  real(wp),parameter :: rfar = 1.0_wp+sqrt(200.0_wp)/7.5_wp

!========================================================================================!
!========================================================================================!
contains  !> MODULE PROCEDURES START HERE
!========================================================================================!
!========================================================================================!

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! CN routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!> logCN derivative saved in dlogCN array
  subroutine gfnff_dlogcoord(n,at,xyz,rab,logCN,dlogCN,thr2,param)
    implicit none
    type(TGFFData),intent(in) :: param
    integer,intent(in)  :: n
    integer,intent(in)  :: at(n)
    real(wp),intent(in)  :: xyz(3,n)
    real(wp),intent(in)  :: rab(n*(n+1)/2)
    real(wp),intent(out) :: logCN(n)
    real(wp),intent(out) :: dlogCN(3,n,n)
    real(wp),intent(in)  :: thr2
    real(wp)             :: cn(n)
    real(wp)             :: dlogdcn(n)
    !> counter
    integer  :: i,j,ij,ii
    !> distances
    real(wp) :: r
    real(wp) :: r0
    real(wp) :: dr
    real(wp),dimension(3) :: rij
    !> treshold
    real(wp) :: thr
    !> cn parameter
    real(wp) :: erfCN
    real(wp) :: dlogdcni
    real(wp) :: dlogdcnj
    real(wp) :: derivative
    !> local parameter
    real(wp),parameter :: kn = -7.5_wp
    !> initialize vaiiables
    cn = 0.0_wp
    logCN = 0.0_wp
    dlogCN = 0.0_wp
    dlogdcni = 0.0_wp
    dlogdcnj = 0.0_wp
    derivative = 0.0_wp
    r = 0.0_wp
    r0 = 0.0_wp
    rij = 0.0_wp
    thr = sqrt(thr2)
    !> create error function CN
    do i = 2,n
      ii = i*(i-1)/2
      do j = 1,i-1
        ij = ii+j
        r = rab(ij)
        if (r .gt. thr) cycle
        r0 = (param%rcov(at(i))+param%rcov(at(j)))
        dr = (r-r0)/r0
        !> hier kommt die CN funktion hin
!           erfCN = create_expCN(16.0d0,r,r0)
        erfCN = 0.5_wp*(1.0_wp+erf(kn*dr))
        cn(i) = cn(i)+erfCN
        cn(j) = cn(j)+erfCN
      end do
    end do
    !> create cutted logarithm CN + derivatives
    !> dlogCN/dCN per atom, evaluated once (instead of once per pair)
    do i = 1,n
      dlogdcn(i) = create_dlogCN(cn(i),param)
    end do
    do i = 1,n
      ii = i*(i-1)/2
      logCN(i) = create_logCN(cn(i),param)
      !> get dlogCN/dCNi
      dlogdcni = dlogdcn(i)
      do j = 1,i-1
        ij = ii+j
        !> get dlogCN/dCNj
        dlogdcnj = dlogdcn(j)
        r = rab(ij)
        if (r .gt. thr) cycle
        r0 = (param%rcov(at(i))+param%rcov(at(j)))
        !> get derfCN/dRij
        derivative = create_derfCN(kn,r,r0)
!           derivative = create_dexpCN(16.0d0,r,r0)
        rij = derivative*(xyz(:,j)-xyz(:,i))/r
        !> project rij gradient onto cartesians
        dlogCN(:,j,j) = dlogdcnj*rij+dlogCN(:,j,j)
        dlogCN(:,i,j) = -dlogdcnj*rij
        dlogCN(:,j,i) = dlogdcni*rij
        dlogCN(:,i,i) = -dlogdcni*rij+dlogCN(:,i,i)
      end do
    end do

  contains

    pure elemental function create_logCN(cn,param) result(count)
      type(TGFFData),intent(in) :: param
      real(wp),intent(in) :: cn
      real(wp) :: count
      count = log(1+exp(param%cnmax))-log(1+exp(param%cnmax-cn))
    end function create_logCN

    pure elemental function create_dlogCN(cn,param) result(count)
      type(TGFFData),intent(in) :: param
      real(wp),intent(in) :: cn
      real(wp) :: count
      count = exp(param%cnmax)/(exp(param%cnmax)+exp(cn))
    end function create_dlogCN

    pure elemental function create_erfCN(k,r,r0) result(count)
      real(wp),intent(in) :: k
      real(wp),intent(in) :: r
      real(wp),intent(in) :: r0
      real(wp) :: count
      real(wp) :: dr
      dr = (r-r0)/r0
      count = 0.5_wp*(1.0_wp+erf(kn*dr))
    end function create_erfCN

    pure elemental function create_derfCN(k,r,r0) result(count)
      real(wp),intent(in) :: k
      real(wp),intent(in) :: r
      real(wp),intent(in) :: r0
      real(wp),parameter :: sqrtpi = 1.77245385091_wp
      real(wp) :: count
      real(wp) :: dr
      dr = (r-r0)/r0
      count = k/sqrtpi*exp(-k**2*dr*dr)/r0
    end function create_derfCN

    pure elemental function create_expCN(k,r,r0) result(count)
      real(wp),intent(in) :: k
      real(wp),intent(in) :: r
      real(wp),intent(in) :: r0
      real(wp) :: count
      count = 1.0_wp/(1.0_wp+exp(-k*(r0/r-1.0_wp)))
    end function create_expCN

    pure elemental function create_dexpCN(k,r,r0) result(count)
      real(wp),intent(in) :: k
      real(wp),intent(in) :: r
      real(wp),intent(in) :: r0
      real(wp) :: count
      real(wp) :: expterm
      expterm = exp(-k*(r0/r-1._wp))
      count = (-k*r0*expterm)/(r**2*((expterm+1._wp)**2))
    end function create_dexpCN

  end subroutine gfnff_dlogcoord

!========================================================================================!

  subroutine gfnff_logcn(n,at,rab,logCN,dlogdcn,thr2,param,prow,pj,pr,pr0)
!*****************************************************************
!* logCN as in gfnff_dlogcoord and dlogdcn(b) = dlogCN(b)/dCN(b),
!* without the derivatives with respect to the coordinates
!* (gfnff_logcn_grad applies those).
!* It also returns the pairs that gfnff_logcn_grad needs, found in
!* the one pass over all pairs that is made here: the partners
!* j < i of atom i are pj(prow(i)+1:prow(i+1)), with the distance
!* in pr and r0 = rcov(i)+rcov(j) in pr0 (arrays of n*(n+1)/2).
!*****************************************************************
    implicit none
    type(TGFFData),intent(in) :: param
    integer,intent(in)  :: n
    integer,intent(in)  :: at(n)
    real(wp),intent(in)  :: rab(n*(n+1)/2)
    real(wp),intent(out) :: logCN(n)
    real(wp),intent(out) :: dlogdcn(n)
    real(wp),intent(in)  :: thr2
    integer,intent(out) :: prow(n+1)
    integer,intent(out) :: pj(n*(n+1)/2)
    real(wp),intent(out) :: pr(n*(n+1)/2),pr0(n*(n+1)/2)
    real(wp) :: cn(n),rc(n),we(n)
    integer  :: jl(n)
    integer  :: i,j,ii,k,m,np
    real(wp) :: r,r0,rci,thr,erfCN
    real(wp),parameter :: kn = -7.5_wp
    cn = 0.0_wp
    thr = sqrt(thr2)
    do i = 1,n
      rc(i) = param%rcov(at(i))
    end do
    np = 0
    do i = 1,n
      prow(i) = np
      ii = i*(i-1)/2
      rci = rc(i)
      !> The pairs of the gradient: within the cutoff and within rfar*r0 (see there).
      !> Every pair is written to the end of the list, which grows only if the pair
      !> belongs to it: a loop without branches.
      m = np
      do j = 1,i-1
        r = rab(ii+j)
        r0 = rci+rc(j)
        pj(m+1) = j
        pr(m+1) = r
        pr0(m+1) = r0
        m = m+merge(1,0,r .le. min(thr,rfar*r0))
      end do
      !> CN: erf(x) is exactly -1 in double precision for x <= -5.93 (1+erf(x) is less
      !> than half a unit in the last place of 1), so a pair adds exactly zero from
      !> kn*dr = -5.93 on, i.e. beyond r = 1.79*r0, which is most pairs within the
      !> cutoff. The pairs up to 1.81*r0 are taken from the list of the row (in the
      !> same way), their error functions are evaluated together (gfnff_verf: the values
      !> of the scalar erf) and the terms are added in the order of j: the same values
      !> in the same order as in a loop over the pairs.
      k = 0
      do j = np+1,m
        jl(k+1) = pj(j)
        we(k+1) = kn*((pr(j)-pr0(j))/pr0(j))
        k = k+merge(1,0,pr(j) .le. 1.81_wp*pr0(j))
      end do
      np = m
      if (k .eq. 0) cycle
#ifdef WITH_VECMATH
      !$omp simd
      do j = 1,k
        we(j) = erf(we(j))
      end do
#else
      call gfnff_verf(k,we)
#endif
      do j = 1,k
        erfCN = 0.5_wp*(1.0_wp+we(j))
        cn(i) = cn(i)+erfCN
        cn(jl(j)) = cn(jl(j))+erfCN
      end do
    end do
    prow(n+1) = np
    do i = 1,n
      dlogdcn(i) = exp(param%cnmax)/(exp(param%cnmax)+exp(cn(i)))
      logCN(i) = log(1+exp(param%cnmax))-log(1+exp(param%cnmax-cn(i)))
    end do
  end subroutine gfnff_logcn

!========================================================================================!

  subroutine gfnff_logcn_grad(n,xyz,dlogdcn,w,prow,pj,pr,pr0,g)
!*****************************************************************
!* g(:,m) = g(:,m) + sum_b w(b) * dlogCN(b)/dxyz(:,m)
!* with the derivatives of gfnff_dlogcoord, dlogCN(:,m,b). With
!* w(b) = dE/dlogCN(b) this is the gradient of all energy terms
!* that depend on the coordinates through logCN.
!* A pair (i,j) within the cutoff contributes
!*   +-(w(i)*dlogdcn(i)+w(j)*dlogdcn(j))*derfCN/dr*(xyz(:,j)-xyz(:,i))/r
!* to atoms j and i, so the 3*n*n derivatives are neither stored
!* nor multiplied with w as a matrix.
!* derfCN/dr has the factor exp(-kn**2*dr**2), dr = (r-r0)/r0,
!* which is below exp(-200) = 1.4e-87 for r > rfar*r0. Such a term
!* is some 70 orders of magnitude below the last bit of the
!* gradient it would be added to (and the factor is a subnormal
!* number or zero from r = 4.55*r0 on, i.e. slow to compute with):
!* those pairs are left out. The pairs are those of the list of
!* gfnff_logcn (prow, pj, pr, pr0).
!*****************************************************************
    implicit none
    integer,intent(in)  :: n
    real(wp),intent(in)  :: xyz(3,n)
    real(wp),intent(in)  :: dlogdcn(n)
    real(wp),intent(in)  :: w(n)
    integer,intent(in)  :: prow(n+1)
    integer,intent(in)  :: pj(n*(n+1)/2)
    real(wp),intent(in)  :: pr(n*(n+1)/2),pr0(n*(n+1)/2)
    real(wp),intent(inout) :: g(3,n)
    real(wp) :: wl(n)
    integer  :: i,j,k,m,ioff
    real(wp) :: gacc(3)
    real(wp) :: wf(n),wx(n),wy(n),wz(n),we(n),px(n),py(n),pz(n)
    do i = 1,n
      wl(i) = w(i)*dlogdcn(i)
    end do
    !> Row-wise: logcn_grad_row computes the terms of atom i with its partners in
    !> loops without dependencies between iterations (the exponentials by gfnff_vexp
    !> in between), and the terms are added in the order of j: the same values in
    !> the same order as in a loop over the pairs.
    do i = 2,n
      ioff = prow(i)
      m = prow(i+1)-ioff
      if (m .eq. 0) cycle
      do k = 1,m
        j = pj(ioff+k)
        wf(k) = wl(i)+wl(j)
        wx(k) = xyz(1,j)
        wy(k) = xyz(2,j)
        wz(k) = xyz(3,j)
      end do
      call logcn_grad_row(m,xyz(1,i),xyz(2,i),xyz(3,i),wx,wy,wz,pr(ioff+1),pr0(ioff+1),wf,we,px,py,pz)
      gacc = 0.0_wp
      do k = 1,m
        j = pj(ioff+k)
        g(1,j) = g(1,j)+px(k)
        g(2,j) = g(2,j)+py(k)
        g(3,j) = g(3,j)+pz(k)
        gacc(1) = gacc(1)-px(k)
        gacc(2) = gacc(2)-py(k)
        gacc(3) = gacc(3)-pz(k)
      end do
      g(:,i) = g(:,i)+gacc
    end do
  end subroutine gfnff_logcn_grad

!========================================================================================!

  subroutine logcn_grad_row(m,xi,yi,zi,xj,yj,zj,r,r0,f,ex,px,py,pz)
!*****************************************************************
!* Terms of gfnff_logcn_grad of atom i with m partners j:
!*   p = f * derfCN/dr * (r_j - r_i)/r,
!*   derfCN/dr = kn/sqrtpi*exp(-kn**2*dr**2)/r0, dr = (r-r0)/r0.
!* ex is a work array. The exponentials are evaluated between
!* two loops that vectorize, by gfnff_vexp: the values of the
!* scalar exp, i.e. those of a loop over pairs. With WITH_VECMATH
!* it is the vector exp of the math library instead (the values
!* differ in the last bits).
!*****************************************************************
    implicit none
    integer,intent(in) :: m
    real(wp),intent(in) :: xi,yi,zi
    real(wp),intent(in) :: xj(m),yj(m),zj(m),r(m),r0(m),f(m)
    real(wp),intent(inout) :: ex(m)
    real(wp),intent(out) :: px(m),py(m),pz(m)
    integer :: k
    real(wp) :: dr,derivative
    real(wp),parameter :: kn = -7.5_wp
    real(wp),parameter :: sqrtpi = 1.77245385091_wp
    !$omp simd private(dr)
    do k = 1,m
      dr = (r(k)-r0(k))/r0(k)
      ex(k) = -kn**2*dr*dr
    end do
#ifdef WITH_VECMATH
    !$omp simd
    do k = 1,m
      ex(k) = exp(ex(k))
    end do
#else
    call gfnff_vexp(m,ex)
#endif
    !$omp simd private(derivative)
    do k = 1,m
      derivative = kn/sqrtpi*ex(k)/r0(k)
      px(k) = f(k)*(derivative*(xj(k)-xi)/r(k))
      py(k) = f(k)*(derivative*(yj(k)-yi)/r(k))
      pz(k) = f(k)*(derivative*(zj(k)-zi)/r(k))
    end do
  end subroutine logcn_grad_row

end module gfnff_cn

