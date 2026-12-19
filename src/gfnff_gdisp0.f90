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
module gfnff_gdisp0
   use iso_fortran_env, only: wp=>real64,stdout=>output_unit
   use gfnff_data_types, only: TDispersionData,initgffdispersion
   use gfnff_helpers, only: lin
   use gfnff_vecmath, only: gfnff_k_c6_row, gfnff_k_d3_row, gfnff_k_d3_dense
   implicit none
   public :: d3_gradient,newD3Model
   private


!========================================================================================!
!========================================================================================!
contains  !> MODULE PROCEDURES START HERE
!========================================================================================!
!========================================================================================!

subroutine newD3Model(dispm,nat,at)
   use disp_dftd3param
   use dftd4param
   implicit none
   type(TDispersionData), intent(out) :: dispm

   integer, intent(in)  :: nat
   integer, intent(in)  :: at(nat)

   integer  :: i,ia,is,icn,j,ja,ii,jj,ij
   integer  :: cncount(0:18)
   real(wp) :: alpha(23),c6

   intrinsic :: nint

!   call init(dispm, maxElem=maxval(at))
   call initGFFDispersion(dispm)

   dispm%atoms = 0
   dispm%nref = 0.0_wp

   !> set up ncount und alpha, also obtain the dimension of the dispmat
   do i = 1, nat
      ia = at(i)
      if (dispm%atoms(ia).eq.0) then
         dispm%nref(ia) = refn(ia)
         do j = 1, dispm%nref(ia)
            is = refsys(j,ia)
            alpha = sscale(is)*secaiw(:,is)
            dispm%cn(j,ia) = refcn(j,ia)
            dispm%alpha(:,j,ia) = max(ascale(j,ia)*(alphaiw(:,j,ia) &
               &                - hcount(j,ia)*alpha), 0.0_wp)
         enddo
      endif
      dispm%atoms(ia) = dispm%atoms(ia)+1
   enddo

   ! integrate C6 coefficients
   do i = 1, maxval(at)
      do j = 1, i
         if (dispm%atoms(i) > 0 .and. dispm%atoms(j) > 0) then
            do ii = 1, dispm%nref(i)
               do jj = 1, dispm%nref(j)
                  alpha = dispm%alpha(:,ii,i)*dispm%alpha(:,jj,j)
                  c6 = thopi * trapzd(alpha)
                  dispm%c6(ii,jj,i,j) = c6
                  dispm%c6(jj,ii,j,i) = c6
               enddo
            enddo
         endif
      enddo
   enddo

end subroutine newD3Model

!> Calculate the weights of the reference system and the derivatives w.r.t.
!  coordination number for later use.
subroutine weight_references(nat, atoms, wf, cn, gwvec, gwdcn)
   use disp_dftd3param
   !> Nr. of atoms (without periodic images)
   integer, intent(in) :: nat
   !> Atomic numbers of every atom.
   integer, intent(in) :: atoms(:)
   !> Exponent for the Gaussian weighting.
   real(wp), intent(in) :: wf
   !> Coordination number of every atom.
   real(wp), intent(in) :: cn(:)
   !> weighting for the atomic reference systems
   real(wp), intent(out) :: gwvec(:, :)
   !> derivative of the weighting function w.r.t. the coordination number
   real(wp), intent(out) :: gwdcn(:, :)

   integer :: iat, ati, iref, icount
   real(wp) :: norm, dnorm, gw, expw, expd, gwk, dgwk

   gwvec = 0.0_wp
   gwdcn = 0.0_wp

   do iat = 1, nat
      ati = atoms(iat)
      norm = 0.0_wp
      dnorm = 0.0_wp
      do iref = 1, number_of_references(ati)
         gw = weight_cn(wf, cn(iat), reference_cn(iref, ati))
         norm = norm + gw
         dnorm = dnorm + 2*wf*(reference_cn(iref, ati) - cn(iat)) * gw
      end do
      norm = 1.0_wp / norm
      do iref = 1, number_of_references(ati)
         expw = weight_cn(wf, cn(iat), reference_cn(iref, ati))
         expd = 2*wf*(reference_cn(iref, ati) - cn(iat)) * expw

         gwk = expw * norm
         if (gwk /= gwk) then
            if (maxval(reference_cn(:number_of_references(ati), ati)) &
               & == reference_cn(iref, ati)) then
               gwk = 1.0_wp
            else
               gwk = 0.0_wp
            endif
         endif
         gwvec(iref, iat) = gwk

         dgwk = expd*norm-expw*dnorm*norm**2
         if (dgwk /= dgwk) then
            dgwk = 0.0_wp
         endif
         gwdcn(iref, iat) = dgwk

      end do
   end do

end subroutine weight_references
!========================================================================================!

!> Calculate the weights of the reference system and the derivatives w.r.t.
!  coordination number for later use.
subroutine weight_references_d4(dispm, nat, atoms, wf, cn, gwvec, gwdcn)
   type(TDispersionData), intent(in) :: dispm
   !> Nr. of atoms (without periodic images)
   integer, intent(in) :: nat
   !> Atomic numbers of every atom.
   integer, intent(in) :: atoms(:)
   !> Exponent for the Gaussian weighting.
   real(wp), intent(in) :: wf
   !> Coordination number of every atom.
   real(wp), intent(in) :: cn(:)
   !> weighting for the atomic reference systems
   real(wp), intent(out) :: gwvec(:, :)
   !> derivative of the weighting function w.r.t. the coordination number
   real(wp), intent(out) :: gwdcn(:, :)

   integer :: iat, ati, iref, icount
   real(wp) :: norm, dnorm, gw, expw, expd, gwk, dgwk

   gwvec = 0.0_wp
   gwdcn = 0.0_wp

   do iat = 1, nat
      ati = atoms(iat)
      norm = 0.0_wp
      dnorm = 0.0_wp
      do iref = 1, dispm%nref(ati)
         gw = weight_cn(wf, cn(iat), dispm%cn(iref, ati))
         norm = norm + gw
         dnorm = dnorm + 2*wf*(dispm%cn(iref, ati) - cn(iat)) * gw
      end do
      norm = 1.0_wp / norm
      do iref = 1, dispm%nref(ati)
         expw = weight_cn(wf, cn(iat), dispm%cn(iref, ati))
         expd = 2*wf*(dispm%cn(iref, ati) - cn(iat)) * expw

         gwk = expw * norm
         if (gwk /= gwk) then
            if (maxval(dispm%cn(:dispm%nref(ati), ati)) &
               & == dispm%cn(iref, ati)) then
               gwk = 1.0_wp
            else
               gwk = 0.0_wp
            endif
         endif
         gwvec(iref, iat) = gwk

         dgwk = expd*norm-expw*dnorm*norm**2
         if (dgwk /= dgwk) then
            dgwk = 0.0_wp
         endif
         gwdcn(iref, iat) = dgwk

      end do
   end do

end subroutine weight_references_d4
!========================================================================================!

!> calculate atomic dispersion coefficients and their derivatives w.r.t.
!  the coordination number.
subroutine get_atomic_c6(nat, atoms, gwvec, gwdcn, c6, dc6dcn)
   use disp_dftd3param
   !> Nr. of atoms (without periodic images)
   integer, intent(in) :: nat
   !> numbers of every atom.
   integer, intent(in) :: atoms(:)
   !> weighting function for the atomic reference systems
   real(wp), intent(in) :: gwvec(:, :)
   !> derivative of the weighting function w.r.t. the coordination number
   real(wp), intent(in) :: gwdcn(:, :)
   !> C6 coefficients for all atom pairs.
   real(wp), intent(out) :: c6(:, :)
   !> derivative of the C6 w.r.t. the coordination number
   real(wp), intent(out) :: dc6dcn(:, :)

   integer :: iat, jat, ati, atj, iref, jref
   real(wp) :: refc6, dc6, dc6dcni, dc6dcnj

   c6 = 0.0_wp
   dc6dcn = 0.0_wp

   do iat = 1, nat
      ati = atoms(iat)
      do jat = 1, iat
         atj = atoms(jat)
         dc6 = 0.0_wp
         dc6dcni = 0.0_wp
         dc6dcnj = 0.0_wp
         do iref = 1, number_of_references(ati)
            do jref = 1, number_of_references(atj)
               refc6 = get_c6(iref, jref, ati, atj)
               dc6 = dc6 + gwvec(iref, iat) * gwvec(jref, jat) * refc6
               dc6dcni = dc6dcni + gwdcn(iref, iat) * gwvec(jref, jat) * refc6
               dc6dcnj = dc6dcnj + gwvec(iref, iat) * gwdcn(jref, jat) * refc6
            end do
         end do
         c6(iat, jat) = dc6
         c6(jat, iat) = dc6
         dc6dcn(iat, jat) = dc6dcni
         dc6dcn(jat, iat) = dc6dcnj
      end do
   end do
end subroutine get_atomic_c6
!========================================================================================!

!> calculate atomic dispersion coefficients and their derivatives w.r.t.
!  the coordination number.
subroutine get_atomic_c6_d4(dispm, nat, atoms, gwvec, gwdcn, c6p, dc6ip, dc6jp)
   use disp_dftd3param, only : get_c6
   type(TDispersionData), intent(in) :: dispm
   !> Nr. of atoms (without periodic images)
   integer, intent(in) :: nat
   !> numbers of every atom.
   integer, intent(in) :: atoms(:)
   !> weighting function for the atomic reference systems
   real(wp), intent(in), contiguous :: gwvec(:, :)
   !> derivative of the weighting function w.r.t. the coordination number
   real(wp), intent(in), contiguous :: gwdcn(:, :)
   !> C6 coefficients for all atom pairs.
   real(wp), intent(out), contiguous :: c6p(:)   !> c6(i,j) at j+i*(i-1)/2, j <= i
   !> derivative of the C6 w.r.t. the coordination number
   real(wp), intent(out), contiguous :: dc6ip(:), dc6jp(:) !> dc6(i,j)/dcn(i) and dc6(i,j)/dcn(j), same order

   integer :: iat, ati, iel, ni
   integer :: elof(118)
   integer :: ioff
   real(wp), allocatable :: u(:, :, :), ud(:, :, :)

   call c6_reference_sums(dispm, nat, atoms, gwvec, gwdcn, elof, u, ud)

   !> Row of atom iat: every element is the sum over the references of iat, from zero
   !> in the order of iref (gfnff_k_c6_row).
   do iat = 1, nat
      ati = atoms(iat)
      iel = elof(ati)
      ni = dispm%nref(ati)
      ioff = iat*(iat-1)/2
      call gfnff_k_c6_row(iat, ni, gwvec(:, iat), gwdcn(:, iat), u(1, 1, iel), ud(1, 1, iel), nat, &
         & c6p(ioff+1:ioff+iat), dc6ip(ioff+1:ioff+iat), dc6jp(ioff+1:ioff+iat))
   end do
end subroutine get_atomic_c6_d4
!========================================================================================!

!> The part of the C6 interpolation that does not depend on the pair: u and ud (see
!> below), for get_atomic_c6_d4 and for d3_gradient, which computes the C6 of a row of
!> pairs right before it uses them.
subroutine c6_reference_sums(dispm, nat, atoms, gwvec, gwdcn, elof, u, ud)
   type(TDispersionData), intent(in) :: dispm
   integer, intent(in) :: nat
   integer, intent(in) :: atoms(:)
   real(wp), intent(in), contiguous :: gwvec(:, :)
   real(wp), intent(in), contiguous :: gwdcn(:, :)
   !> number of each element among those present (0: not present)
   integer, intent(out) :: elof(118)
   !> u(j, iref, iel) = sum_jref c6ref(iref, jref, Z(iel), Z_j) gw(jref, j), ud with dgw/dcn
   real(wp), allocatable, intent(out) :: u(:, :, :), ud(:, :, :)

   integer :: iat, jat, ati, atj, iref, jref, nel, iel, ni, nj
   real(wp) :: g, gd
   real(wp) :: acc(size(gwvec, 1)), accd(size(gwvec, 1))
   integer :: elz(118)

   !> c6(i,j) = sum_{iref,jref} gw(iref,i) c6ref(iref,jref,Z_i,Z_j) gw(jref,j). The inner
   !> sum over jref depends on atom j and on the element of atom i only, so it is done
   !> once per atom and element present (u, and ud with dgw/dcn instead of gw):
   !> O(nat * nelements * nref**2 + nat**2 * nref) instead of O(nat**2 * nref**2).
   !> u and ud are stored with atom j as the first index, so that the sum over iref
   !> for all partners j of an atom i runs over contiguous data (same order of the
   !> terms for each pair as before).
   nel = 0
   elof = 0
   do iat = 1, nat
      if (elof(atoms(iat)) == 0) then
         nel = nel + 1
         elof(atoms(iat)) = nel
         elz(nel) = atoms(iat)
      end if
   end do
   allocate(u(nat, size(gwvec, 1), nel), ud(nat, size(gwvec, 1), nel))
   !> The sums over jref for all iref at once (acc, accd): each one adds its terms in
   !> the order of jref as before, and the additions of different iref do not wait
   !> for each other.
   do jat = 1, nat
      atj = atoms(jat)
      nj = dispm%nref(atj)
      do iel = 1, nel
         ati = elz(iel)
         ni = dispm%nref(ati)
         acc(1:ni) = 0.0_wp
         accd(1:ni) = 0.0_wp
         do jref = 1, nj
            g = gwvec(jref, jat)
            gd = gwdcn(jref, jat)
            !$omp simd
            do iref = 1, ni
               acc(iref) = acc(iref) + dispm%c6(iref, jref, ati, atj) * g
               accd(iref) = accd(iref) + dispm%c6(iref, jref, ati, atj) * gd
            end do
         end do
         do iref = 1, ni
            u(jat, iref, iel) = acc(iref)
            ud(jat, iref, iel) = accd(iref)
         end do
      end do
   end do
end subroutine c6_reference_sums
!========================================================================================!

subroutine d3_gradient(dispm, nat, at, xyz, npair, pairlist, zeta_scale, radii, &
      & r4r2, weighting_factor, dispscale, cn, dEdcnsum, energy, gradient, rowptr, zeta_atom)
   use disp_dftd3param
   type(TDispersionData), intent(in) :: dispm
   integer, intent(in) :: nat
   integer, intent(in) :: at(:)
   real(wp), intent(in) :: xyz(:, :)
   integer, intent(in) :: npair
   integer, intent(in) :: pairlist(:, :)
   real(wp), intent(in), contiguous :: zeta_scale(:)
   real(wp), intent(in) :: r4r2(:)
   real(wp), intent(in) :: radii(:)

   real(wp), intent(in) :: dispscale
   real(wp), intent(in) :: weighting_factor
   real(wp), intent(in) :: cn(:)
   !> dE/dCN of the dispersion energy is added to dEdcnsum; the caller turns the sum
   !> over all CN-dependent terms into a gradient (was: gradient += dcndr * dEdcn here)
   real(wp), intent(inout) :: dEdcnsum(:)

   real(wp), intent(inout) :: energy
   real(wp), intent(inout) :: gradient(:, :)
   !> optional: the caller states that the pair list is ordered by rows, pairs
   !> rowptr(iat)+1..rowptr(iat+1) belonging to atom iat with jat < iat ascending
   integer, intent(in), optional :: rowptr(:)
   !> optional: one factor per atom with zeta_scale(ij) = zeta_atom(i)*zeta_atom(j) bit for
   !> bit for every pair (the caller has checked that). The row-wise evaluation then forms
   !> the products itself and does not read zeta_scale: 8 bytes per pair less per call.
   real(wp), intent(in), optional :: zeta_atom(:)

   integer :: max_ref
   integer :: iat, jat, ati, atj, ij, img

   real(wp) :: r4r2ij, r0, rij(3), r2, t6, t8, t10, d6, d8, d10
   real(wp) :: dE, dG(3), disp, ddisp
   integer :: irow
   real(wp) :: eacc, dacc, gacc(3)

   real(wp), allocatable :: gw(:, :), dgwdcn(:, :)
   real(wp), allocatable :: c6p(:), dc6ip(:), dc6jp(:)
   real(wp), allocatable :: energies(:), dEdcn(:)

   !> row-wise evaluation (see below)
   logical :: rowwise, dense
   integer :: m, k, ioff, ntyp, it, jt, previ, prevj
   integer, allocatable :: rfirst(:), rcnt(:), ityp(:), typz(:), tb(:), jl(:)
   real(wp), allocatable :: xs(:), ys(:), zs(:), r03t(:, :), r04t(:, :), rrt(:, :)
   real(wp), allocatable :: ev(:), di(:), dj(:), gx(:), gy(:), gz(:)
   real(wp), allocatable :: gsx(:), gsy(:), gsz(:)
   real(wp), allocatable :: xb(:), yb(:), zb(:), c6b(:), dcib(:), dcjb(:), zetab(:)
   !> C6 of one row of pairs (row-wise evaluation): reference sums, the row
   integer :: elof(118), iel, ni
   real(wp), allocatable :: u(:, :, :), ud(:, :, :), c6r(:), dcir(:), dcjr(:)
   !> zeta of the pairs from one factor per atom (zeta_atom present)
   logical :: zfac
   real(wp) :: zi
   real(wp), allocatable :: zat(:)

   max_ref = maxval(dispm%nref(at))
   !> (gw and dgwdcn are set by weight_references_d4, every element of them)
   allocate(gw(max_ref, nat), dgwdcn(max_ref, nat))
   allocate(energies(nat), dEdcn(nat), source=0.0_wp)

   call weight_references_d4(dispm, nat, at, weighting_factor, cn, gw, dgwdcn)

   !gw = gw*zeta_scale
   !dgwdcn = dgwdcn*zeta_scale

   !> Is the pair list ordered by rows (iat ascending, jat < iat ascending within a row),
   !> as gfnff_eg builds it? Then rfirst/rcnt give the pairs of each row.
   allocate(rfirst(nat), rcnt(nat))
   rcnt = 0
   rowwise = .true.
   previ = 0
   prevj = 0
   if (present(rowptr)) then
      do iat = 1, nat
         rfirst(iat) = rowptr(iat) + 1
         rcnt(iat) = rowptr(iat+1) - rowptr(iat)
      end do
   else
   do img = 1, npair
      iat = pairlist(1, img)
      jat = pairlist(2, img)
      if (iat /= previ) then
         if (iat < previ) then
            rowwise = .false.
            exit
         end if
         rfirst(iat) = img
         previ = iat
         prevj = 0
      end if
      if (jat <= prevj .or. jat >= iat) then
         rowwise = .false.
         exit
      end if
      rcnt(iat) = rcnt(iat) + 1
      prevj = jat
   end do
   end if

   !> C6 and its derivatives of the pairs. Row-wise evaluation: only the sums over the
   !> references that do not depend on the pair here; the C6 of the pairs of a row are
   !> computed when the row is, into three arrays of the length of a row (the same
   !> numbers as from get_atomic_c6_d4, which fills three arrays over all pairs: 3*8
   !> bytes per pair that every energy call wrote and read again).
   if (rowwise) then
      call c6_reference_sums(dispm, nat, at, gw, dgwdcn, elof, u, ud)
   else
      allocate(c6p(nat*(nat+1)/2), dc6ip(nat*(nat+1)/2), dc6jp(nat*(nat+1)/2))
      call get_atomic_c6_d4(dispm, nat, at, gw, dgwdcn, c6p, dc6ip, dc6jp)
   end if

   if (rowwise) then
   !> Row-wise evaluation. For one atom iat the pair terms of all its partners jat are
   !> computed by a kernel (gfnff_kernels.c) in a loop without dependencies between
   !> iterations, from contiguous arrays: coordinates stored per component, the packed pair arrays
   !> (contiguous in jat for a fixed iat), and r0**3, r0**4 and 2*r4r2ij looked up per pair
   !> of element types. The results are then added to the accumulators in the order of the
   !> pair list, with the same arithmetic per pair as in the loop over pairs below, so
   !> the result of a single thread is unchanged. A row that lacks some jat < iat (beyond
   !> the cutoff) is gathered into buffers first.
   allocate(xs(nat), ys(nat), zs(nat), ityp(nat), typz(nat))
   zfac = present(zeta_atom)
   allocate(zat(nat))
   if (zfac) zat(:) = zeta_atom(1:nat)
   ntyp = 0
   do iat = 1, nat
      xs(iat) = xyz(1, iat)
      ys(iat) = xyz(2, iat)
      zs(iat) = xyz(3, iat)
      ityp(iat) = 0
      do k = 1, ntyp
         if (typz(k) == at(iat)) ityp(iat) = k
      end do
      if (ityp(iat) == 0) then
         ntyp = ntyp + 1
         typz(ntyp) = at(iat)
         ityp(iat) = ntyp
      end if
   end do
   allocate(r03t(ntyp, ntyp), r04t(ntyp, ntyp), rrt(ntyp, ntyp))
   do it = 1, ntyp      !> type of iat
      ati = typz(it)
      do jt = 1, ntyp   !> type of jat
         atj = typz(jt)
         r4r2ij = 3*r4r2(ati)*r4r2(atj)
         r0 = radii(min(ati, atj)+max(ati, atj)*(max(ati, atj)-1)/2) !> radii(lin(ati, atj))
         r03t(jt, it) = r0**3
         r04t(jt, it) = r0**4
         rrt(jt, it) = 2*r4r2ij
      end do
   end do

   !$omp parallel default(none) &
   !$omp reduction(+:energies, gradient, dEdcn) &
   !$omp shared(nat, at, dispm, gw, dgwdcn, u, ud, elof, pairlist, zeta_scale, dispscale, rfirst, rcnt, &
   !$omp&       xs, ys, zs, ityp, ntyp, r03t, r04t, rrt, zfac, zat) &
   !$omp private(iat, jat, m, k, ioff, img, dense, eacc, dacc, gacc, ev, di, dj, gx, gy, gz, &
   !$omp&        xb, yb, zb, c6b, dcib, dcjb, zetab, tb, jl, gsx, gsy, gsz, ati, iel, ni, c6r, dcir, dcjr, zi)
   allocate(ev(nat), di(nat), dj(nat), gx(nat), gy(nat), gz(nat))
   allocate(c6r(nat), dcir(nat), dcjr(nat))
   !> gradient of this thread, one array per component (added to gradient at the end)
   allocate(gsx(nat), gsy(nat), gsz(nat), source=0.0_wp)
   allocate(xb(nat), yb(nat), zb(nat), c6b(nat), dcib(nat), dcjb(nat), zetab(nat), tb(nat), jl(nat))
   !$omp do schedule(static, 8)
   do iat = 1, nat
      m = rcnt(iat)
      if (m == 0) cycle
      ioff = iat*(iat-1)/2
      !> C6 of atom iat with jat = 1..iat: every element is the sum over the references
      !> of iat, from zero in the order of iref (gfnff_k_c6_row)
      ati = at(iat)
      iel = elof(ati)
      ni = dispm%nref(ati)
      call gfnff_k_c6_row(iat, ni, gw(:, iat), dgwdcn(:, iat), u(1, 1, iel), ud(1, 1, iel), nat, &
         & c6r, dcir, dcjr)
      dense = (m == iat-1)
      if (dense) then
         !> partners 1..iat-1: everything is contiguous already; the kernel adds
         !> the terms to the partners as well (independent updates)
         !> zeta of a pair: the product of the two factors, or the stored product times one
         if (zfac) then
            call gfnff_k_d3_dense(m, xs(iat), ys(iat), zs(iat), xs, ys, zs, ityp, &
               & r03t(1, ityp(iat)), r04t(1, ityp(iat)), rrt(1, ityp(iat)), &
               & c6r, dcir, dcjr, zat(iat), zat, dispscale, &
               & ev, di, dj, gx, gy, gz, energies, dEdcn, gsx, gsy, gsz)
         else
            call gfnff_k_d3_dense(m, xs(iat), ys(iat), zs(iat), xs, ys, zs, ityp, &
               & r03t(1, ityp(iat)), r04t(1, ityp(iat)), rrt(1, ityp(iat)), &
               & c6r, dcir, dcjr, 1.0_wp, zeta_scale(ioff+1:ioff+m), dispscale, &
               & ev, di, dj, gx, gy, gz, energies, dEdcn, gsx, gsy, gsz)
         end if
      else
         img = rfirst(iat)-1
         do k = 1, m
            jat = pairlist(2, img+k)
            jl(k) = jat
            xb(k) = xs(jat)
            yb(k) = ys(jat)
            zb(k) = zs(jat)
            tb(k) = ityp(jat)
            c6b(k) = c6r(jat)
            dcib(k) = dcir(jat)
            dcjb(k) = dcjr(jat)
            if (zfac) then
               zetab(k) = zat(jat)
            else
               zetab(k) = zeta_scale(ioff+jat)
            end if
         end do
         if (zfac) then
            zi = zat(iat)
         else
            zi = 1.0_wp
         end if
         call gfnff_k_d3_row(m, xs(iat), ys(iat), zs(iat), xb, yb, zb, tb, &
            & r03t(1, ityp(iat)), r04t(1, ityp(iat)), rrt(1, ityp(iat)), &
            & c6b, dcib, dcjb, zi, zetab, dispscale, ev, di, dj, gx, gy, gz)
         !> partners: independent updates
         do k = 1, m
            jat = jl(k)
            energies(jat) = energies(jat) + ev(k)
            dEdcn(jat) = dEdcn(jat) - dj(k)
            gsx(jat) = gsx(jat) - gx(k)
            gsy(jat) = gsy(jat) - gy(k)
            gsz(jat) = gsz(jat) - gz(k)
         end do
      end if
      !> atom iat: sums over its row, in the order of the pair list
      eacc = 0.0_wp
      dacc = 0.0_wp
      gacc = 0.0_wp
      do k = 1, m
         eacc = eacc + ev(k)
         dacc = dacc - di(k)
         gacc(1) = gacc(1) + gx(k)
         gacc(2) = gacc(2) + gy(k)
         gacc(3) = gacc(3) + gz(k)
      end do
      energies(iat) = energies(iat) + eacc
      dEdcn(iat) = dEdcn(iat) + dacc
      gsx(iat) = gsx(iat) + gacc(1)
      gsy(iat) = gsy(iat) + gacc(2)
      gsz(iat) = gsz(iat) + gacc(3)
   end do
   !$omp end do
   do iat = 1, nat
      gradient(1, iat) = gradient(1, iat) + gsx(iat)
      gradient(2, iat) = gradient(2, iat) + gsy(iat)
      gradient(3, iat) = gradient(3, iat) + gsz(iat)
   end do
   deallocate(ev, di, dj, gx, gy, gz, xb, yb, zb, c6b, dcib, dcjb, zetab, tb, jl, gsx, gsy, gsz)
   deallocate(c6r, dcir, dcjr)
   !$omp end parallel

   else
   !> General pair list: one pair after the other.
   !> The pairs come row by row (iat ascending, jat < iat). The contributions to atom
   !> iat of its own row are summed in registers (eacc, dacc, gacc) and added when the
   !> row ends: its (private) entries are still zero then, since only later rows add
   !> to them as jat, so the result is the same as adding them one by one.
   !$omp parallel default(none) &
   !$omp reduction(+:energies, gradient, dEdcn) &
   !$omp shared(at, xyz, npair, pairlist, zeta_scale, dispscale, radii, r4r2, c6p, &
   !$omp&       dc6ip, dc6jp) &
   !$omp private(ij, img, iat, jat, ati, atj, r2, rij, r4r2ij, r0, t6, t8, t10, &
   !$omp&        d6, d8, d10, disp, ddisp, dE, dG, irow, eacc, dacc, gacc)
   irow = 0
   eacc = 0.0_wp
   dacc = 0.0_wp
   gacc = 0.0_wp
   !$omp do schedule(static)
   do img = 1, npair
      iat = pairlist(1, img)
      jat = pairlist(2, img)
      if (iat /= irow) then
         if (irow > 0) then
            energies(irow) = energies(irow) + eacc
            dEdcn(irow) = dEdcn(irow) + dacc
            gradient(:, irow) = gradient(:, irow) + gacc
         end if
         irow = iat
         eacc = 0.0_wp
         dacc = 0.0_wp
         gacc = 0.0_wp
      end if
      ij = jat + iat*(iat-1)/2
      ati = at(iat)
      atj = at(jat)
      rij = xyz(:, iat) - xyz(:, jat)
      r2 = sum(rij**2)

      r4r2ij = 3*r4r2(ati)*r4r2(atj)
      r0 = radii(min(ati, atj)+max(ati, atj)*(max(ati, atj)-1)/2) !> radii(lin(ati, atj))

      t6 = 1._wp/(r2**3+r0**3)
      t8 = 1._wp/(r2**4+r0**4)

      d6 = -6*r2**2*t6**2
      d8 = -8*r2**3*t8**2

      disp = (t6 + 2*r4r2ij*t8) * zeta_scale(ij)*dispscale
      ddisp= (d6 + 2*r4r2ij*d8) * zeta_scale(ij)*dispscale

      dE = -c6p(ij)*disp * 0.5_wp
      dG = -c6p(ij)*ddisp*rij
      !> (the virial, sigma += spread(dG,1,3)*spread(rij,2,3)/2, is not needed here;
      !>  computing it cost two temporary arrays per pair)

      eacc = eacc + dE                        !> energies(iat) += dE
      dacc = dacc - dc6ip(ij) * disp          !> dEdcn(iat) -= ...
      if (iat /= jat) then
         energies(jat) = energies(jat) + dE
         dEdcn(jat) = dEdcn(jat) - dc6jp(ij) * disp
         gacc = gacc + dG                     !> gradient(:, iat) += dG
         gradient(:, jat) = gradient(:, jat) - dG
      endif

   enddo
   !$omp end do
   if (irow > 0) then
      energies(irow) = energies(irow) + eacc
      dEdcn(irow) = dEdcn(irow) + dacc
      gradient(:, irow) = gradient(:, irow) + gacc
   end if
   !$omp end parallel

   end if

   dEdcnsum(1:nat) = dEdcnsum(1:nat) + dEdcn(1:nat)

   energy = sum(energies)

end subroutine d3_gradient

real(wp) pure elemental function weight_cn(wf,cn,cnref) result(cngw)
   real(wp),intent(in) :: wf, cn, cnref
   intrinsic :: exp
   cngw = exp ( -wf * ( cn - cnref )**2 )
end function weight_cn

real(wp) pure elemental function pair_scale(iat, jat) result(scale)
   integer, intent(in) :: iat, jat
   if (iat == jat) then
      scale = 0.5_wp
   else
      scale = 1.0_wp
   endif
end function pair_scale

pure function trapzd(pol)
   real(wp),intent(in) :: pol(23)
   real(wp)            :: trapzd

   real(wp)            :: tmp1, tmp2
   real(wp),parameter  :: freq(23) = (/ &
&   0.000001_wp,0.050000_wp,0.100000_wp, &
&   0.200000_wp,0.300000_wp,0.400000_wp, &
&   0.500000_wp,0.600000_wp,0.700000_wp, &
&   0.800000_wp,0.900000_wp,1.000000_wp, &
&   1.200000_wp,1.400000_wp,1.600000_wp, &
&   1.800000_wp,2.000000_wp,2.500000_wp, &
&   3.000000_wp,4.000000_wp,5.000000_wp, &
&   7.500000_wp,10.00000_wp /)
!  just precalculate all weights and get the job done
   real(wp),parameter :: weights(23) = 0.5_wp * (/ &
&  ( freq (2) - freq (1) ),  &
&  ( freq (2) - freq (1) ) + ( freq (3) - freq (2) ),  &
&  ( freq (3) - freq (2) ) + ( freq (4) - freq (3) ),  &
&  ( freq (4) - freq (3) ) + ( freq (5) - freq (4) ),  &
&  ( freq (5) - freq (4) ) + ( freq (6) - freq (5) ),  &
&  ( freq (6) - freq (5) ) + ( freq (7) - freq (6) ),  &
&  ( freq (7) - freq (6) ) + ( freq (8) - freq (7) ),  &
&  ( freq (8) - freq (7) ) + ( freq (9) - freq (8) ),  &
&  ( freq (9) - freq (8) ) + ( freq(10) - freq (9) ),  &
&  ( freq(10) - freq (9) ) + ( freq(11) - freq(10) ),  &
&  ( freq(11) - freq(10) ) + ( freq(12) - freq(11) ),  &
&  ( freq(12) - freq(11) ) + ( freq(13) - freq(12) ),  &
&  ( freq(13) - freq(12) ) + ( freq(14) - freq(13) ),  &
&  ( freq(14) - freq(13) ) + ( freq(15) - freq(14) ),  &
&  ( freq(15) - freq(14) ) + ( freq(16) - freq(15) ),  &
&  ( freq(16) - freq(15) ) + ( freq(17) - freq(16) ),  &
&  ( freq(17) - freq(16) ) + ( freq(18) - freq(17) ),  &
&  ( freq(18) - freq(17) ) + ( freq(19) - freq(18) ),  &
&  ( freq(19) - freq(18) ) + ( freq(20) - freq(19) ),  &
&  ( freq(20) - freq(19) ) + ( freq(21) - freq(20) ),  &
&  ( freq(21) - freq(20) ) + ( freq(22) - freq(21) ),  &
&  ( freq(22) - freq(21) ) + ( freq(23) - freq(22) ),  &
&  ( freq(23) - freq(22) ) /)

   trapzd = sum(pol*weights)

end function trapzd



!========================================================================================!
end module gfnff_gdisp0
