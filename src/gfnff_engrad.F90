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
module gfnff_engrad_module
  use iso_fortran_env,only:wp => real64,sp => real32,stdout => output_unit
  use gfnff_ini2
  use gfnff_data_types,only:TGFFData,TGFFNeighbourList,new,TGFFTopology
  use gfnff_gbsa,only:TBorn
  use gfnff_param,only:sqrtZr4r2
  use gfnff_helpers
  use gfnff_math_wrapper
  use gfnff_vecmath,only:gfnff_k_dist_row,gfnff_k_rep_dense,gfnff_k_rep_list, &
     &                 gfnff_k_es_row,gfnff_k_eeq_row,gfnff_k_batm,gfnff_k_bend,gfnff_k_tors, &
     &                 gfnff_k_bonded,gfnff_k_bonded_block,gfnff_k_hb1,gfnff_k_hb2,gfnff_k_hb2_ld, &
     &                 gfnff_k_hbterms
  implicit none
  private
  public :: gfnff_eg,gfnff_results

  type :: gfnff_results
    real(wp) :: e_total = 0.0_wp
    real(wp) :: e_rep = 0.0_wp
    real(wp) :: e_es = 0.0_wp
    real(wp) :: e_disp = 0.0_wp
    real(wp) :: e_xb = 0.0_wp
    real(wp) :: g_born = 0.0_wp
    real(wp) :: g_sasa = 0.0_wp
    real(wp) :: g_hb = 0.0_wp
    real(wp) :: g_shift = 0.0_wp
    real(wp) :: dipole(3) = (/0.0_wp,0.0_wp,0.0_wp/)
    real(wp) :: g_solv = 0.0_wp
    real(wp) :: gnorm = 0.0_wp
    real(wp) :: e_bond = 0.0_wp
    real(wp) :: e_angl = 0.0_wp
    real(wp) :: e_tors = 0.0_wp
    real(wp) :: e_hb = 0.0_wp
    real(wp) :: e_batm = 0.0_wp
    real(wp) :: e_ext = 0.0_wp
  end type gfnff_results

  real(wp),private,parameter :: pi = 3.1415926535897932385_wp
  real(wp),private,parameter :: sqrtpi = 1.77245385091_wp
  !> length of the small local arrays of the HB routines: the neighbours of an atom
  !> (topo%nb has 20 rows, the last one holds their number)
  integer,private,parameter :: hbmxnb = 20
  !> the kernel for the default HB terms of the second list (gfnff_k_hb2) by the number
  !> of neighbours of B: 0 = its results not yet compared with those of abhgfnff_eg2new,
  !> 1 = the same, -1 = not the same (the routine computes these terms then); see
  !> hb2_kernel_check
  integer,private,save :: hb2kstate(0:hbmxnb) = 0

!========================================================================================!
!========================================================================================!
contains  !> MODULE PROCEDURES START HERE
!========================================================================================!
!========================================================================================!

!---------------------------------------------------
!> GFN-FF
!> energy and analytical gradient for given xyz and
!> charge ichrg
!> requires D3 ini (rcov,r2r4,copyc6) as well as
!> gfnff_ini call
!>
!> the total energy is
!> ees + edisp + erep + ebond + eangl + etors + ehb + exb + ebatm + eext
!>
!> uses EEQ charge and D3 routines
!> basic trigonometry for bending and torsion angles
!> taken slightly modified from QMDFF code
!> repulsion and rabguess from xtb GFN0 part
!>
!> requires setup of
!>     integer,allocatable :: blist(:,:)
!>     integer,allocatable :: alist(:,:)
!>     integer,allocatable :: tlist(:,:)
!>     integer,allocatable ::b3list(:,:)
!>     real(wp),allocatable:: vbond(:,:)
!>     real(wp),allocatable:: vangl(:,:)
!>     real(wp),allocatable:: vtors(:,:)
!>     chi,gam,alp,cnf
!>     repa,repz,alphanb
!> 
!---------------------------------------------------
  subroutine gfnff_eg(pr,n,ichrg,at,xyz,makeq,g,etot,res_gff, &
  &          param,topo,nlist,solvation,update,version,accuracy,io,alphanb,bpair,eeqgam)

    use gfnff_param,only:efield,gffVersion,gfnff_thresholds
    use gfnff_gdisp0
    use gfnff_cn
    use gfnff_rab
    implicit none
    character(len=*),parameter :: source = 'gfnff_eg'
    type(gfnff_results),intent(out) :: res_gff

    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    type(TGFFNeighbourList),intent(inout) :: nlist
    !> The tables over all pairs that are only read here: topo%alphanb, topo%bpair and
    !> gammij = 1/sqrt(alpeeq(i)+alpeeq(j)) of the EEQ model (pairs j < i, packed). The
    !> caller passes the arrays of the topology or the copies that all topologies with the
    !> same values share (module gfnff_shared); they are used instead of topo%...
    real(wp),intent(in) :: alphanb(n*(n+1)/2)
    integer,intent(in) :: bpair(n*(n+1)/2)
    real(wp),intent(in) :: eeqgam(n*(n+1)/2)

    type(TBorn),allocatable,intent(inout) :: solvation
    logical,intent(in) :: update
    integer,intent(in) :: version
    real(wp),intent(in) :: accuracy
    integer,intent(out) :: io
    integer,intent(in) :: n
    integer,intent(in) :: ichrg
    integer,intent(in) :: at(n)
    real(wp),intent(in) :: xyz(3,n)
    real(wp),intent(inout) :: g(3,n)
    real(wp),intent(inout) :: etot
    logical,intent(in) :: pr
    logical,intent(in) :: makeq

    real(wp) :: edisp,ees,ebond,eangl,etors,erep,ehb,exb,ebatm,eext
    real(wp) :: gsolv,gborn,ghb,gsasa,gshift

    integer  :: i,j,k,l,m,ij,nd3
    integer  :: ati,atj,iat,jat
    integer  :: hbA,hbB
    integer  :: lin
    logical  :: ex,require_update
    integer  :: nhb1,nhb2,nxb
    real(wp) ::  r2,rab,qq0,erff,dd,dum1,r3(3),t8,dum,t22,t39
    real(wp) ::  dx,dy,dz,yy,t4,t5,t6,alpha,t20
    real(wp) ::  repab,t16,t19,t26,t27,xa,ya,za,cosa,de,t28
    real(wp) ::  gammij,eesinf,etmp,phi
    real(wp) ::  rn,dr,g3tmp(3,3),g4tmp(3,4)
    real(wp) :: rij,gacc(3)

    real(wp),allocatable :: rab0(:),dri0(:),drj0(:),eeqtmp(:)
    !> cn: logCN; dlogdcn: dlogCN/dCN; wcn: dE/dlogCN summed over all terms that
    !> depend on logCN (dispersion, EEQ, bond lengths), turned into a gradient by
    !> one call of gfnff_logcn_grad
    real(wp),allocatable :: cn(:),dlogdcn(:),wcn(:),qtmp(:)
    real(wp),allocatable :: hb_cn(:),hb_dhh(:,:),hb_dbh(:,:,:)
    !> srab: the distances of all pairs. Their squares are not stored (the array was
    !> a seventh of all that an energy call writes): whoever needs one forms it again
    !> from the coordinates, ((dx*dx)+(dy*dy))+(dz*dz), which is the same number
    !> every time, here and in the kernels (sqdist in gfnff_kernels.c). The
    !> parentheses around the products are needed for that: without them the
    !> compiler may fuse a product and a sum into one operation where the
    !> processor has one, and the result is then rounded differently. (gfortran
    !> keeps to them in scalar code, which all of these places are; it does not in
    !> loops that it turns into vector code.)
    !> Where a pair is only asked whether its squared distance r2 is below a cutoff
    !> thr (the list of the dispersion, the partners of the repulsion), the distance
    !> r answers: the square root is rounded correctly, so it does not decrease when
    !> its argument grows, and therefore r < sqrt(thr) only if r2 < thr and
    !> r > sqrt(thr) only if r2 > thr. The square is formed just for r = sqrt(thr)
    !> and for a distance that is not a number.
    real(wp),allocatable :: srab(:)
    !> partners of every atom within the cutoff of the repulsion (counted with the
    !> distances)
    integer,allocatable :: nrepin(:)
    !> coordinates per component, work arrays and per-component gradients of the row-wise pair loops
    real(wp),allocatable :: xs(:),ys(:),zs(:)
    real(wp),allocatable :: wa(:),wb(:),w3x(:),w3y(:),w3z(:),gsx(:),gsy(:),gsz(:)
    real(wp),allocatable :: wc(:),wd(:),we(:),wxj(:),wyj(:),wzj(:)
    real(wp),allocatable :: zrp(:)   !> repz of every atom
    !> bonded three-body term: charge factor and element parameter of every atom,
    !> input and output of the kernel for b3blk triples
    real(wp),allocatable :: b3f(:),b3z(:),bin(:,:),bout(:,:)
    integer,parameter :: b3blk = 128
    integer,allocatable :: jl(:)
    integer :: nrp,nin
    !> angle and torsion terms by the kernels: covalent radius of every atom, terms per
    !> call, whether the kernels are used
    real(wp),allocatable :: rcat(:)
    integer :: btblk
    logical :: btkern
    !> pairs of the CN gradient (gfnff_logcn makes the list, gfnff_logcn_grad uses it)
    integer,allocatable :: cnrow(:),cnj(:)
    real(wp),allocatable :: cnr(:),cnr0(:)
    real(wp),allocatable :: g5tmp(:,:)
    real(wp),allocatable :: hbga(:,:),hbgt(:,:) !> work space of abhgfnff_eg3
    integer,allocatable :: d3list(:,:),d3row(:)
    integer :: ihbt,nhbt,hbtouch(24) !> atoms touched by an HB term (see the HB loop)
    !> HB terms of the first list by blocks of hb1blk entries (see the HB loop)
    integer,parameter :: hb1blk = 256
    integer :: ib,np1
    !> the default HB terms of the second list by a kernel (see the HB loop)
    integer :: inb,hb2ld,hb2ok,hb2s
    integer,allocatable :: hb2st(:)
    real(wp),allocatable :: hb2e(:),hb2g(:,:)
    !type(tb_timer) :: timer
    real(wp) :: dispthr,cnthr,repthr,hbthr1,hbthr2
    !> square roots of the two cutoffs and the distance of a pair, see "srab" above
    real(wp) :: rdisp,rrep
    logical :: within

    call gfnff_thresholds(accuracy,dispthr,cnthr,repthr,hbthr1,hbthr2)
    rdisp = sqrt(dispthr)
    rrep = sqrt(repthr)

    io = 0 !> return status

    g = 0
    exb = 0
    ehb = 0
    erep = 0
    ees = 0
    edisp = 0
    ebond = 0
    eangl = 0
    etors = 0
    ebatm = 0
    eext = 0

    gsolv = 0.0d0
    gsasa = 0.0d0
    gborn = 0.0d0
    ghb = 0.0d0
    gshift = 0.0d0

    allocate (srab(n*(n+1)/2),nrepin(n),qtmp(n),g5tmp(3,n), &
   &         eeqtmp(n*(n+1)/2),d3list(2,n*(n+1)/2),cn(n),dlogdcn(n),wcn(n), &
   &         hb_dhh(3,n),hb_cn(n))
    if (allocated(topo%bond_hb_B)) then
      allocate (hb_dbh(3,max(1,size(topo%bond_hb_B,1)),max(1,topo%bond_hb_nr)))
    else
      allocate (hb_dbh(3,1,1))
    end if

!      if (pr) call timer%new(10 + count([allocated(solvation)]),.false.)

!      if (pr) call timer%measure(1,'distance/D3 list')
    allocate (d3row(n+1))
    allocate (xs(n),ys(n),zs(n),zrp(n))
    xs(:) = xyz(1,:)
    ys(:) = xyz(2,:)
    zs(:) = xyz(3,:)
    do i = 1,n
      zrp(i) = param%repz(at(i))
    end do
    nd3 = 0
    do i = 1,n
      d3row(i) = nd3   !> pairs d3row(i)+1..d3row(i+1) of the D3 list belong to atom i
      ij = i*(i-1)/2
      !> The distances of the row (srab), and how many of them are within the cutoff
      !> of the dispersion (m) and of the repulsion (nrepin).
      m = gfnff_k_dist_row(i-1,xs(i),ys(i),zs(i),xs,ys,zs,dispthr,repthr,srab(ij+1),nrepin(i))
      if (m .eq. i-1) then
        !> all partners: d3_gradient takes such a row without reading its pairs
        nd3 = nd3+m
      else
        !> the pairs with a squared distance < dispthr, decided by the distance
        !> wherever that is enough (see srab above)
        do j = 1,i-1
          rij = srab(ij+j)
          if (rij .lt. rdisp) then
            within = .true.
          else if (rij .gt. rdisp) then
            within = .false.
          else
            dx = xs(i)-xs(j)
            dy = ys(i)-ys(j)
            dz = zs(i)-zs(j)
            within = ((dx*dx)+(dy*dy))+(dz*dz) .lt. dispthr
          end if
          if (within) then
            nd3 = nd3+1
            d3list(1,nd3) = i
            d3list(2,nd3) = j
          end if
        end do
      end if
!> The loop above only runs over the off diagonal elements
!> This initializes the unitialized diagonal to zero but does not
!> add it to the dispersion list.
      srab(ij+i) = 0.0d0
    end do
    d3row(n+1) = nd3
!      if (pr) call timer%measure(1)

!!!!!!!!!!!!
! Setup HB
!!!!!!!!!!!!

!      if (pr) call timer%measure(10,'HB/XB (incl list setup)')
    if (allocated(nlist%q)) then
      nlist%initialized = size(nlist%q) == n
    end if
    call gfnff_hbset0(n,at,xyz,topo,bpair,nhb1,nhb2,nxb,hbthr1,hbthr2)
    nlist%initialized = nlist%initialized.and.nhb1 <= nlist%nhb1 &
       & .and.nhb2 <= nlist%nhb2.and.nxb <= nlist%nxb
    require_update = .not.nlist%initialized
    nlist%force_hbond_update = nhb1 .ne. nlist%nhb1 &
                         & .or.nhb2 .ne. nlist%nhb2 &
                         & .or.nxb .ne. nlist%nxb   &
                         & .or. require_update
    if (.not.nlist%initialized) then
      call new(nlist,n,5*nhb1,5*nhb2,3*nxb)
      nlist%hbrefgeo(:,:) = xyz
    end if
    if (update.or.require_update) then
      call gfnff_hbset(n,at,xyz,topo,bpair,nlist,hbthr1,hbthr2)
    end if
!      if (pr) call timer%measure(10)

!!!!!!!!!!!!!
! Setup
! GBSA
!!!!!!!!!!!!!
#ifdef WITH_GBSA
    if (allocated(solvation)) then
!      call timer%measure(11, "GBSA")
      call solvation%update(at,xyz)
!      call timer%measure(11)
    end if
#endif
!!!!!!!!!!!!!
! REP part
! non-bonded
!!!!!!!!!!!!!

!      if (pr) call timer%measure(2,'non bonded repulsion')
    !> Row-wise: a kernel (gfnff_kernels.c) computes the terms of atom iat with its
    !> partners jat < iat in loops without dependencies between iterations (the
    !> exponentials by gfnff_vexp in between), and the terms are added in the order of
    !> jat: every term has the same value and is added in the same order as in the
    !> former loop over pairs. The partners that count are those within the cutoff
    !> that are not bonded to iat. If at least half of a row is within the cutoff
    !> (always, for a molecule smaller than the cutoff of 22 bohr), the row is computed
    !> as it is stored, contiguous in jat (gfnff_k_rep_dense, which also adds the terms
    !> to the partners), with zero for the partners that do not count: adding zero
    !> changes no sum. Otherwise the partners that count are collected first.
    !> The gradient is summed per component (gsx, gsy, gsz of this thread); that of
    !> atom iat from its own row is summed in gacc and added after the row; its entry
    !> is still zero then (later rows add to it as jat).
    !$omp parallel default(none) reduction(+:erep, g) &
    !$omp shared(n, xs, ys, zs, zrp, srab, nrepin, repthr, rrep, param, alphanb, bpair) &
    !$omp private(iat, jat, m, ij, k, nrp, nin, gacc, jl, wa, wb, wc, wd, we, w3x, w3y, w3z, wxj, wyj, wzj, &
    !$omp&        gsx, gsy, gsz, dx, dy, dz, rij, within)
    allocate (jl(n),wa(n),wb(n),wc(n),wd(n),we(n),w3x(n),w3y(n),w3z(n),wxj(n),wyj(n),wzj(n))
    allocate (gsx(n),gsy(n),gsz(n),source=0.0_wp)
    !$omp do
    do iat = 1,n
      m = iat*(iat-1)/2
      nin = nrepin(iat)
      if (nin .eq. 0) cycle
      if (2*nin .ge. iat-1) then
        nrp = iat-1
        call gfnff_k_rep_dense(nrp,xs(iat),ys(iat),zs(iat),zrp(iat),param%repscaln,xs,ys,zs, &
           &                   srab(m+1),alphanb(m+1),zrp,bpair(m+1),repthr, &
           &                   wd,we,w3x,w3y,w3z,gsx,gsy,gsz,erep,gacc)
      else
        nrp = 0
        !> the partners with a squared distance <= repthr that are not bonded to
        !> iat, the distance deciding wherever that is enough (see srab above)
        do jat = 1,iat-1
          jl(nrp+1) = jat
          rij = srab(m+jat)
          within = rij .lt. rrep
          if (.not.(within.or.rij .gt. rrep)) then
            dx = xs(iat)-xs(jat)
            dy = ys(iat)-ys(jat)
            dz = zs(iat)-zs(jat)
            within = ((dx*dx)+(dy*dy))+(dz*dz) .le. repthr
          end if
          nrp = nrp+merge(1,0,within.and.bpair(m+jat) .ne. 1)
        end do
        if (nrp .eq. 0) cycle
        do k = 1,nrp
          jat = jl(k)
          ij = m+jat
          wa(k) = srab(ij)
          wb(k) = alphanb(ij)
          wc(k) = zrp(jat)
          wxj(k) = xs(jat)
          wyj(k) = ys(jat)
          wzj(k) = zs(jat)
        end do
        call gfnff_k_rep_list(nrp,xs(iat),ys(iat),zs(iat),zrp(iat),param%repscaln, &
           &                  wxj,wyj,wzj,wa,wb,wc,wd,we,w3x,w3y,w3z)
        do k = 1,nrp
          jat = jl(k)
          gsx(jat) = gsx(jat)+w3x(k)
          gsy(jat) = gsy(jat)+w3y(k)
          gsz(jat) = gsz(jat)+w3z(k)
        end do
        gacc = 0.0_wp
        do k = 1,nrp
          erep = erep+we(k) !energy
          gacc(1) = gacc(1)-w3x(k)           !> g(:,iat) = g(:,iat)-r3
          gacc(2) = gacc(2)-w3y(k)
          gacc(3) = gacc(3)-w3z(k)
        end do
      end if
      gsx(iat) = gsx(iat)+gacc(1)
      gsy(iat) = gsy(iat)+gacc(2)
      gsz(iat) = gsz(iat)+gacc(3)
    end do
    !$omp end do
    do iat = 1,n
      g(1,iat) = g(1,iat)+gsx(iat)
      g(2,iat) = g(2,iat)+gsy(iat)
      g(3,iat) = g(3,iat)+gsz(iat)
    end do
    deallocate (jl,wa,wb,wc,wd,we,w3x,w3y,w3z,wxj,wyj,wzj,gsx,gsy,gsz)
    !$omp end parallel
!      if (pr) call timer%measure(2)

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! just a extremely crude mode for 2D-3D conversion
! i.e. an harmonic potential with estimated Re
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    if (version == gffVersion%harmonic2020) then
      ebond = 0
      !$omp parallel do default(none) reduction(+:ebond, g) &
      !$omp shared(topo, param, xyz, at) private(i, iat, jat, rab, r2, r3, rn, dum)
      do i = 1,topo%nbond
        iat = topo%blist(1,i)
        jat = topo%blist(2,i)
        r3 = xyz(:,iat)-xyz(:,jat)
        rab = sqrt(sum(r3*r3))
        rn = 0.7*(param%rcov(at(iat))+param%rcov(at(jat)))
        r2 = rn-rab
        ebond = ebond+0.1d0*r2**2  ! fixfc = 0.1
        dum = 0.1d0*2.0d0*r2/rab
        g(:,jat) = g(:,jat)+dum*r3
        g(:,iat) = g(:,iat)-dum*r3
      end do
      !$omp end parallel do
      etot = ebond+erep
      return
    end if

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! erf CN and gradient for disp
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!      if (pr) call timer%measure(3,'dCN')
    allocate (cnrow(n+1),cnj(n*(n+1)/2),cnr(n*(n+1)/2),cnr0(n*(n+1)/2))
    call gfnff_logcn(n,at,srab,cn,dlogdcn,cnthr,param,cnrow,cnj,cnr,cnr0) ! new erf used in GFN0
    wcn = 0.0_wp
    if (sum(topo%nr_hb) .gt. 0) call dncoord_erf(n,at,xyz,param%rcov,hb_cn,hb_dhh,hb_dbh,900.0d0,topo) ! HB erf CN
!      if (pr) call timer%measure(3)

!!!!!!
! EEQ
!!!!!!

!      if (pr) call timer%measure(4,'EEQ energy and q')
    call goed_gfnff(accuracy .gt. 1,n,at,srab,&         ! modified version
   &                dfloat(ichrg),eeqtmp,cn,nlist%q,ees,solvation,param,topo,io,eeqgam)  ! without dq/dr
!    if (pr) call timer%measure(4)

!!!!!!!!
!D3(BJ)
!!!!!!!!

!      if (pr) call timer%measure(5,'D3')
    if (nd3 .gt. 0) then
      !> (zetaat: the factors of zetac6, if their products are zetac6 bit for bit)
      if (allocated(topo%zetaat)) then
        call d3_gradient(topo%dispm,n,at,xyz,nd3,d3list,topo%zetac6, &
           & param%d3r0,sqrtZr4r2,4.0d0,param%dispscale,cn,wcn,edisp,g,rowptr=d3row, &
           & zeta_atom=topo%zetaat)
      else
        call d3_gradient(topo%dispm,n,at,xyz,nd3,d3list,topo%zetac6, &
           & param%d3r0,sqrtZr4r2,4.0d0,param%dispscale,cn,wcn,edisp,g,rowptr=d3row)
      end if
    end if
    deallocate (d3list,d3row)
!      if (pr) call timer%measure(5)

!!!!!!!!
! ES part
!!!!!!!!
!      if (pr) call timer%measure(6,'EEQ gradient')
    !> Row-wise: the pair terms of atom i with all j < i are computed by a kernel
    !> (gfnff_k_es_row, gfnff_kernels.c) from contiguous data (coordinates per
    !> component, the packed pair arrays) in loops without dependencies between
    !> iterations; the exponentials are evaluated by gfnff_vexp in between. The kernel
    !> subtracts the terms from the gradients of the partners; their sum for atom i is
    !> formed here in the order of j. Every term has the same value and is added in
    !> the same order as in the former loop over pairs.
    !$omp parallel default(none) reduction (+:g) &
    !$omp shared(nlist,n,srab,eeqtmp,xs,ys,zs,eeqgam) &
    !$omp private(i,j,k,gacc,wa,w3x,w3y,w3z,gsx,gsy,gsz)
    allocate (wa(n),w3x(n),w3y(n),w3z(n))
    allocate (gsx(n),gsy(n),gsz(n),source=0.0_wp)
    !$omp do
    do i = 1,n
      if (i .eq. 1) cycle
      k = i*(i-1)/2
      call gfnff_k_es_row(i-1,xs(i),ys(i),zs(i),nlist%q(i),xs,ys,zs,nlist%q,srab(k+1), &
         &                eeqgam(k+1),eeqtmp(k+1),wa,w3x,w3y,w3z,gsx,gsy,gsz,gacc)
      gsx(i) = gsx(i)+gacc(1)            !> g(:,i) = g(:,i)+gacc
      gsy(i) = gsy(i)+gacc(2)
      gsz(i) = gsz(i)+gacc(3)
    end do
    !$omp end do
    do i = 1,n
      g(1,i) = g(1,i)+gsx(i)
      g(2,i) = g(2,i)+gsy(i)
      g(3,i) = g(3,i)+gsz(i)
    end do
    deallocate (wa,w3x,w3y,w3z,gsx,gsy,gsz)
    !$omp end parallel
    if (.not.pr) deallocate (eeqtmp)

#ifdef WITH_GBSA
    if (allocated(solvation)) then
!         call timer%measure(11, "GBSA")
      call solvation%addGradient(at,xyz,nlist%q,nlist%q,g)
      call solvation%getEnergyParts(nlist%q,nlist%q,gborn,ghb,gsasa, &
         & gshift)
      gsolv = gsasa+gborn+ghb+gshift
!         call timer%measure(11)
    else
      gborn = 0.0d0
      ghb = 0.0d0
    end if
#endif

    !> dE/dlogCN of the EEQ energy (was: g = g - dcn*qtmp)
    do i = 1,n
      qtmp(i) = nlist%q(i)*param%cnf(at(i))/(2.0d0*sqrt(cn(i))+1.d-16)
      wcn(i) = wcn(i)-qtmp(i)
    end do
!      if (pr) call timer%measure(6)

!!!!!!!!!!!!!!!!!!
! SRB bonded part
!!!!!!!!!!!!!!!!!!

!      if (pr) call timer%measure(7,'bonds')
    if (topo%nbond .gt. 0) then
      allocate (rab0(topo%nbond),dri0(topo%nbond),drj0(topo%nbond))
      rab0(:) = topo%vbond(1,:) ! shifts
      !> bond length estimates and their derivatives w.r.t. logCN of the two atoms
      call gfnffdrab(n,at,cn,topo%nbond,topo%blist,rab0,dri0,drj0)

      !$omp parallel do default(none) reduction(+:g, ebond, wcn) &
      !$omp shared(dri0, drj0, topo, param, rab0, srab, xyz, at, &
      !$omp&        hb_cn, hb_dhh, hb_dbh, n) &
      !$omp private(i, k, iat, jat, ij, rab, rij, t8, dr, dum, yy, &
      !$omp& dx, dy, dz, t4, t5, t6, ati, atj)
      do i = 1,topo%nbond
        iat = topo%blist(1,i)
        jat = topo%blist(2,i)
        ati = at(iat)
        atj = at(jat)
        ij = iat*(iat-1)/2+jat
        rab = srab(ij)
        rij = rab0(i)
        if (topo%nr_hb(i) .ge. 1) then
          call egbond_hb(i,iat,jat,rab,rij,dri0(i),drj0(i),hb_cn,hb_dhh,hb_dbh, &
          &              n,at,xyz,ebond,g,wcn,param,topo)
        else
          call egbond(i,iat,jat,rab,rij,dri0(i),drj0(i),n,at,xyz,ebond,g,wcn,topo)
        end if
      end do
      !$omp end parallel do

      deallocate (hb_dhh,hb_dbh)

!!!!!!!!!!!!!!!!!!
! bonded REP
!!!!!!!!!!!!!!!!!!

      !$omp parallel do default(none) reduction(+:erep, g) &
      !$omp shared(topo, param, at, srab, xyz) &
      !$omp private(i, iat, jat, ij, xa, ya, za, dx, dy, dz, rab, ati, atj, &
      !$omp& alpha, repab, t16, t19, t26, t27)
      do i = 1,topo%nbond
        iat = topo%blist(1,i)
        jat = topo%blist(2,i)
        ij = iat*(iat-1)/2+jat
        xa = xyz(1,iat)
        ya = xyz(2,iat)
        za = xyz(3,iat)
        dx = xa-xyz(1,jat)
        dy = ya-xyz(2,jat)
        dz = za-xyz(3,jat)
        rab = srab(ij)
        ati = at(iat)
        atj = at(jat)
        alpha = sqrt(param%repa(ati)*param%repa(atj))
        repab = param%repz(ati)*param%repz(atj)*param%repscalb
        t16 = rab*sqrt(rab) !> r2**0.75, without a pow() call
        t19 = t16*t16
        t26 = exp(-alpha*t16)*repab
        erep = erep+t26/rab !energy
        t27 = t26*(1.5d0*alpha*t16+1.0d0)/t19
        g(1,iat) = g(1,iat)-dx*t27
        g(2,iat) = g(2,iat)-dy*t27
        g(3,iat) = g(3,iat)-dz*t27
        g(1,jat) = g(1,jat)+dx*t27
        g(2,jat) = g(2,jat)+dy*t27
        g(3,jat) = g(3,jat)+dz*t27
      end do
      !$omp end parallel do
    end if

    !> gradient of the dispersion, EEQ and bond terms through logCN
    call gfnff_logcn_grad(n,xyz,dlogdcn,wcn,cnrow,cnj,cnr,cnr0,g)
    deallocate (cnrow,cnj,cnr,cnr0)
!      if (pr) call timer%measure(7)

!!!!!!!!!!!!!!!!!!
! bend
!!!!!!!!!!!!!!!!!!

!      if (pr) call timer%measure(8,'bend and torsion')
    !> The angle and torsion terms are computed btblk terms at a time by the kernels
    !> gfnff_k_bend and gfnff_k_tors (gfnff_kernels.c), which add gradients and
    !> energies in the order of the terms with the values of egbend and egtors. The
    !> loops over terms below them remain for comparisons (GFNFF_BONDED=fortran) and
    !> for lists of another layout.
    btkern = gfnff_k_bonded() .ne. 0
    if (btkern.and.topo%nangl .gt. 0) btkern = size(topo%alist,1) .eq. 3.and.size(topo%vangl,1) .eq. 2
    if (btkern.and.topo%ntors .gt. 0) btkern = size(topo%tlist,1) .eq. 5.and.size(topo%vtors,1) .eq. 2
    if (btkern) then
      btblk = gfnff_k_bonded_block()
      allocate (rcat(n))
      do i = 1,n
        rcat(i) = param%rcov(at(i))
      end do
    end if

    if (topo%nangl .gt. 0) then
      if (btkern) then
        !$omp parallel do default(none) schedule(static) reduction (+:eangl, g) &
        !$omp shared(xyz, topo, param, rcat, btblk) private(m, nin, nrp)
        do m = 1,(topo%nangl+btblk-1)/btblk
          nin = (m-1)*btblk               !> angles before this block
          nrp = min(btblk,topo%nangl-nin) !> angles of this block
          call gfnff_k_bend(nrp,topo%alist(1,nin+1),topo%vangl(1,nin+1),xyz,rcat, &
             &              param%atcuta,pi,g,eangl)
        end do
        !$omp end parallel do
      else
        !$omp parallel do default(none) reduction (+:eangl, g) &
        !$omp shared(n, at, xyz, topo, param) &
        !$omp private(m, j, i, k, etmp, g3tmp)
        do m = 1,topo%nangl
          j = topo%alist(1,m)
          i = topo%alist(2,m)
          k = topo%alist(3,m)
          call egbend(m,j,i,k,n,at,xyz,etmp,g3tmp,param,topo)
          g(1:3,j) = g(1:3,j)+g3tmp(1:3,1)
          g(1:3,i) = g(1:3,i)+g3tmp(1:3,2)
          g(1:3,k) = g(1:3,k)+g3tmp(1:3,3)
          eangl = eangl+etmp
        end do
        !$omp end parallel do
      end if
    end if

!!!!!!!!!!!!!!!!!!
! torsion
!!!!!!!!!!!!!!!!!!

    if (topo%ntors .gt. 0) then
      if (btkern) then
        !$omp parallel do default(none) schedule(static) reduction(+:etors, g) &
        !$omp shared(xyz, topo, param, rcat, btblk) private(m, nin, nrp)
        do m = 1,(topo%ntors+btblk-1)/btblk
          nin = (m-1)*btblk               !> terms before this block
          nrp = min(btblk,topo%ntors-nin) !> terms of this block
          call gfnff_k_tors(nrp,topo%tlist(1,nin+1),topo%vtors(1,nin+1),xyz,rcat, &
             &              param%atcutt,pi,g,etors)
        end do
        !$omp end parallel do
      else
        !$omp parallel do default(none) reduction(+:etors, g) &
        !$omp shared(param, topo, n, at, xyz) &
        !$omp private(m, i, j, k, l, etmp, g4tmp)
        do m = 1,topo%ntors
          i = topo%tlist(1,m)
          j = topo%tlist(2,m)
          k = topo%tlist(3,m)
          l = topo%tlist(4,m)
          call egtors(m,i,j,k,l,n,at,xyz,etmp,g4tmp,param,topo)
          g(1:3,i) = g(1:3,i)+g4tmp(1:3,1)
          g(1:3,j) = g(1:3,j)+g4tmp(1:3,2)
          g(1:3,k) = g(1:3,k)+g4tmp(1:3,3)
          g(1:3,l) = g(1:3,l)+g4tmp(1:3,4)
          etors = etors+etmp
        end do
        !$omp end parallel do
      end if
    end if
    if (allocated(rcat)) deallocate (rcat)
!      if (pr) call timer%measure(8)


!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! triple bonded carbon torsion potential
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

   if (allocated(topo%sTorsl)) then
      m = size(topo%sTorsl(1,:))
      if (m.ne.0) then
         do i=1, m
               call sTors_eg(m, n, xyz, topo, etmp, g5tmp)
               etors = etors + etmp
               g = g + g5tmp
         enddo
      endif
   endif

!!!!!!!!!!!!!!!!!!
! BONDED ATM
!!!!!!!!!!!!!!!!!!

!      if (pr) call timer%measure(9,'bonded ATM')
    if (topo%nbatm .gt. 0) then
      !> The terms of b3blk triples at a time: what a triple needs is collected
      !> (distances, strength c9 = product of the charge factors and element
      !> parameters of its atoms, distance vectors), a kernel (gfnff_k_batm,
      !> gfnff_kernels.c) computes energies and gradients in a loop without
      !> dependencies between iterations, and they are added in the order of the
      !> triples: the same values in the same order as in a loop over the triples
      !> (the term is the one of the D3 ATM code).
      allocate (b3f(n),b3z(n))
      do i = 1,n
        b3f(i) = min(max(1.d0-3.0d0*topo%qa(i),-4.0d0),4.0d0)
        b3z(i) = param%zb3atm(at(i))
      end do
      !$omp parallel default(none) reduction(+:ebatm, g) &
      !$omp shared(xyz, srab, topo, b3f, b3z) &
      !$omp private(i, j, k, l, m, ij, nrp, nin, bin, bout)
      allocate (bin(b3blk,16),bout(b3blk,11))
      !$omp do schedule(static)
      do m = 1,(topo%nbatm+b3blk-1)/b3blk
        nin = (m-1)*b3blk               !> triples before this block
        nrp = min(b3blk,topo%nbatm-nin) !> triples of this block
        do i = 1,nrp
          j = topo%b3list(1,nin+i)
          k = topo%b3list(2,nin+i)
          l = topo%b3list(3,nin+i)
          !> (columns 1-3, the squared distances: the kernel, from columns 8-16)
          ij = min(j,k)+max(j,k)*(max(j,k)-1)/2
          bin(i,4) = srab(ij)
          ij = min(k,l)+max(k,l)*(max(k,l)-1)/2
          bin(i,5) = srab(ij)
          ij = min(j,l)+max(j,l)*(max(j,l)-1)/2
          bin(i,6) = srab(ij)
          bin(i,7) = b3f(j)*b3f(k)*b3f(l)*b3z(j)*b3z(k)*b3z(l)
          bin(i,8) = xyz(1,k)-xyz(1,j)
          bin(i,9) = xyz(2,k)-xyz(2,j)
          bin(i,10) = xyz(3,k)-xyz(3,j)
          bin(i,11) = xyz(1,l)-xyz(1,j)
          bin(i,12) = xyz(2,l)-xyz(2,j)
          bin(i,13) = xyz(3,l)-xyz(3,j)
          bin(i,14) = xyz(1,l)-xyz(1,k)
          bin(i,15) = xyz(2,l)-xyz(2,k)
          bin(i,16) = xyz(3,l)-xyz(3,k)
        end do
        call gfnff_k_batm(nrp,b3blk,bin,bout)
        do i = 1,nrp
          j = topo%b3list(1,nin+i)
          k = topo%b3list(2,nin+i)
          l = topo%b3list(3,nin+i)
          g(1,j) = g(1,j)+bout(i,2)
          g(2,j) = g(2,j)+bout(i,3)
          g(3,j) = g(3,j)+bout(i,4)
          g(1,k) = g(1,k)+bout(i,5)
          g(2,k) = g(2,k)+bout(i,6)
          g(3,k) = g(3,k)+bout(i,7)
          g(1,l) = g(1,l)+bout(i,8)
          g(2,l) = g(2,l)+bout(i,9)
          g(3,l) = g(3,l)+bout(i,10)
          ebatm = ebatm+bout(i,1)
        end do
      end do
      !$omp end do
      deallocate (bin,bout)
      !$omp end parallel
      deallocate (b3f,b3z)
    end if
!      if (pr) call timer%measure(9)

!!!!!!!!!!!!!!!!!!
! EHB
!!!!!!!!!!!!!!!!!!

!      if (pr) call timer%measure(10,'HB/XB (incl list setup)')

    if (nlist%nhb1 .gt. 0.or.nlist%nhb2 .gt. 0) call gfnff_hbq_update(n,topo%qa,param,nlist)

    if (nlist%nhb1 .gt. 0.and.param%hbalp .eq. 6.0_wp.and.gfnff_k_hbterms() .ne. 0) then
      !> A kernel (gfnff_k_hb1) computes the terms of a block of entries side by side and
      !> adds them to g and ehb (here the copies of the reduction) in the order of the
      !> entries. The entries that leave abhgfnff_eg1 at its first test (most do, with a
      !> zero energy and gradient) add nothing: the same sums, since copies that start
      !> at +0 never hold -0, and only -0 would change by adding +0.
      !$omp parallel do default(none) reduction(+:ehb, g) &
      !$omp shared(topo, nlist, param, n, at, xyz, srab) &
      !$omp private(ib, np1)
      do ib = 1,nlist%nhb1,hb1blk
        np1 = gfnff_k_hb1(min(hb1blk,nlist%nhb1-ib+1),nlist%hblist1(1,ib),at,param%rad,srab, &
           &              xyz,nlist%hbq,topo%hbbas,topo%hbaci,param%hbacut,param%hblongcut, &
           &              param%hbscut,g,ehb)
      end do
      !$omp end parallel do
    else if (nlist%nhb1 .gt. 0) then
      !$omp parallel do default(none) reduction(+:ehb, g) &
      !$omp shared(topo, nlist, param, n, at, xyz, srab) &
      !$omp private(i, j, k, l, etmp, g3tmp)
      do i = 1,nlist%nhb1
        j = nlist%hblist1(1,i)
        k = nlist%hblist1(2,i)
        l = nlist%hblist1(3,i)
        call abhgfnff_eg1(n,j,k,l,at,xyz,nlist%hbq,srab,etmp,g3tmp,param,topo)
        g(1:3,j) = g(1:3,j)+g3tmp(1:3,1)
        g(1:3,k) = g(1:3,k)+g3tmp(1:3,2)
        g(1:3,l) = g(1:3,l)+g3tmp(1:3,3)
        ehb = ehb+etmp
      end do
      !$omp end parallel do
    end if

    if (nlist%nhb2 .gt. 0) then
      !> g5tmp is kept zero between terms. abhgfnff_eg2_rnr and abhgfnff_eg2new write
      !> only A, B, H and the neighbours of B (j, k, l, nb(:,k)), abhgfnff_eg3 only A, B,
      !> H, C = nb(1,k) and the neighbours of C, so only those entries are added to g
      !> and reset.
      g5tmp = 0.0_wp
      allocate (hbga(3,n),hbgt(3,n))
      !> The default terms (abhgfnff_eg2new) of entries whose B has at most four
      !> neighbours are computed by a kernel before the loop: hb2st(i) = 1 if the
      !> entry leaves the routine at its first test (no energy and gradient; such an
      !> entry adds only zeros to g and ehb below, which changes nothing: the copies
      !> of the reduction start at +0 and therefore never hold -0), 2 if its energy
      !> and gradients are in hb2e(i) and hb2g(:,i); the loop places them as the
      !> routine does. hb2st(i) = 0: the loop calls the routines. The kernel is used for
      !> a number of neighbours of B only after its results matched those of the routine
      !> bit for bit (hb2_kernel_check), as some of the routine's exponentials depend on
      !> how the compiler turned its loop into vector code.
      hb2ld = gfnff_k_hb2_ld()
      allocate (hb2st(nlist%nhb2),hb2e(nlist%nhb2),hb2g(hb2ld,nlist%nhb2))
      hb2ok = 0
      if (param%hbalp .eq. 6.0_wp.and.gfnff_k_hbterms() .ne. 0) then
        do hb2s = 0,hbmxnb
          !$omp atomic read
          inb = hb2kstate(hb2s)
          if (inb .ge. 0) hb2ok = ibset(hb2ok,hb2s)
        end do
      end if
      if (hb2ok .ne. 0) then
        call gfnff_k_hb2(nlist%nhb2,nlist%hblist2,at,param%rad,srab,xyz,nlist%hbq, &
           &             topo%hbbas,topo%hbaci,topo%nb,param%hbacut,param%hblongcut, &
           &             param%hbscut,param%hbnbcut,param%hbabmix,param%xhaci_globabh, &
           &             hb2ok,hb2st,hb2e,hb2g)
        call hb2_kernel_check(n,at,xyz,srab,param,topo,nlist,hb2st,hb2e,hb2g)
      else
        hb2st = 0
      end if
      !$omp parallel do default(none) reduction(+:ehb, g) &
      !$omp shared(topo, nlist, param, n, at, xyz, srab, hb2st, hb2e, hb2g) &
      !$omp private(i, j, k, l, etmp, ihbt, nhbt, hbtouch, hbga, hbgt, inb, hb2s) firstprivate(g5tmp)
      do i = 1,nlist%nhb2
        if (hb2st(i) .eq. 1) cycle
        j = nlist%hblist2(1,i)
        k = nlist%hblist2(2,i)
        l = nlist%hblist2(3,i)
        !Carbonyl case R-C=O...H_A, Nitro case R-N=O...H_A
        if (at(k) .eq. 8.and.topo%nb(20,k) .eq. 1.and. &
           & (at(topo%nb(1,k)) .eq. 6.or.at(topo%nb(1,k)) .eq. 7)) then
          call abhgfnff_eg3(n,j,k,l,at,xyz,nlist%hbq,srab, &
             & etmp,g5tmp,param,topo,hbga,hbgt)
          !> touched: A, B, H, C = nb(1,B) and the neighbours of C
          hbtouch(1:4) = [j,k,l,topo%nb(1,k)]
          nhbt = 4+topo%nb(20,topo%nb(1,k))
          hbtouch(5:nhbt) = topo%nb(1:topo%nb(20,topo%nb(1,k)),topo%nb(1,k))
          do ihbt = 1,nhbt
            if (any(hbtouch(1:ihbt-1) .eq. hbtouch(ihbt))) cycle
            g(1:3,hbtouch(ihbt)) = g(1:3,hbtouch(ihbt))+g5tmp(1:3,hbtouch(ihbt))
            g5tmp(1:3,hbtouch(ihbt)) = 0.0_wp
          end do
        else
          if (at(k) .eq. 7.and.topo%nb(20,k) .eq. 2) then
            !N hetero aromat
            call abhgfnff_eg2_rnr(n,j,k,l,at,xyz,nlist%hbq,srab, &
               & etmp,g5tmp,param,topo)
          else if (hb2st(i) .eq. 2) then
            !Default, by the kernel
            etmp = hb2e(i)
            hb2s = topo%nb(20,k)
            if (j .ne. k.and.j .ne. l.and.k .ne. l.and..not.any(topo%nb(1:hb2s,k) .eq. j) &
               & .and..not.any(topo%nb(1:hb2s,k) .eq. l)) then
              !> A, B, H and the neighbours of B all differ: each gradient is added to g
              !> directly, the same sums as through g5tmp below (there 0 + x is added, which
              !> is x except for x = -0, and adding -0 or +0 to g gives the same: the copies
              !> of the reduction start at +0 and never hold -0)
              g(1:3,j) = g(1:3,j)+hb2g(1:3,i)
              g(1:3,k) = g(1:3,k)+hb2g(4:6,i)
              g(1:3,l) = g(1:3,l)+hb2g(7:9,i)
              do inb = 1,hb2s
                g(1:3,topo%nb(inb,k)) = g(1:3,topo%nb(inb,k))+hb2g(7+3*inb:9+3*inb,i)
              end do
              ehb = ehb+etmp
              cycle
            end if
            !> placed as abhgfnff_eg2new places it
            g5tmp(1:3,j) = g5tmp(1:3,j)+hb2g(1:3,i)
            g5tmp(1:3,k) = g5tmp(1:3,k)+hb2g(4:6,i)
            g5tmp(1:3,l) = g5tmp(1:3,l)+hb2g(7:9,i)
            do inb = 1,hb2s
              g5tmp(1:3,topo%nb(inb,k)) = g5tmp(1:3,topo%nb(inb,k))+hb2g(7+3*inb:9+3*inb,i)
            end do
          else
            !Default
            call abhgfnff_eg2new(n,j,k,l,at,xyz,nlist%hbq,srab, &
               & etmp,g5tmp,param,topo)
          end if
          hbtouch(1:3) = [j,k,l]
          nhbt = 3+topo%nb(20,k)
          hbtouch(4:nhbt) = topo%nb(1:topo%nb(20,k),k)
          do ihbt = 1,nhbt
            if (any(hbtouch(1:ihbt-1) .eq. hbtouch(ihbt))) cycle
            g(1:3,hbtouch(ihbt)) = g(1:3,hbtouch(ihbt))+g5tmp(1:3,hbtouch(ihbt))
            g5tmp(1:3,hbtouch(ihbt)) = 0.0_wp
          end do
        end if
        ehb = ehb+etmp
      end do
      !$omp end parallel do
      deallocate (hbga,hbgt,hb2st,hb2e,hb2g)
    end if

!!!!!!!!!!!!!!!!!!
! EXB
!!!!!!!!!!!!!!!!!!

    if (nlist%nxb .gt. 0) then
      !$omp parallel do default(none) reduction(+:exb, g) &
      !$omp shared(topo, nlist, param, n, at, xyz) &
      !$omp private(i, j, k, l, etmp, g3tmp)
      do i = 1,nlist%nxb
        j = nlist%hblist3(1,i)
        k = nlist%hblist3(2,i)
        l = nlist%hblist3(3,i)
        call rbxgfnff_eg(n,j,k,l,at,xyz,topo%qa,etmp,g3tmp,param)
        g(1:3,j) = g(1:3,j)+g3tmp(1:3,1)
        g(1:3,k) = g(1:3,k)+g3tmp(1:3,2)
        g(1:3,l) = g(1:3,l)+g3tmp(1:3,3)
        exb = exb+etmp
      end do
      !$omp end parallel do
    end if
!     if (pr) call timer%measure(10)

!!!!!!!!!!!!!!!!!!
! external stuff
!!!!!!!!!!!!!!!!!!

    if (sum(abs(efield)) .gt. 1d-6) then
      do i = 1,n
        r3(:) = -nlist%q(i)*efield(:)
        g(:,i) = g(:,i)+r3(:)
        eext = eext+r3(1)*(xyz(1,i)-topo%xyze0(1,i))+&
 &                  r3(2)*(xyz(2,i)-topo%xyze0(2,i))+&
 &                  r3(3)*(xyz(3,i)-topo%xyze0(3,i))
      end do
    end if

!!!!!!!!!!!!!!!!!!!!!!!!!!
! total energy summation
!!!!!!!!!!!!!!!!!!!!!!!!!!
    etot = ees+edisp+erep+ebond &
   &       +eangl+etors+ehb+exb+ebatm+eext &
   &       +gsolv

!!!!!!!!!!!!!!!!!!
! printout
!!!!!!!!!!!!!!!!!!
    if (pr) then
!        call timer%write(6,'E+G')
      if (abs(sum(nlist%q)-ichrg) .gt. 1.d-1) then ! check EEQ only once
        write (stdout,*) nlist%q
        write (stdout,*) sum(nlist%q),ichrg
        write (stdout,'("EEQ charge constrain error ",a)') source
        io = 1
        return
      end if
      r3 = 0
      do i = 1,n
        r3(:) = r3(:)+nlist%q(i)*xyz(:,i)
      end do

!> just for fit De calc
      srab = 1.d+6
      cn = 0
!> asymtotically for R=inf, Etot is the SIE contaminted EES
!> which is computed here to get the atomization energy De,n,at(n)
      call goed_gfnff(.true.,n,at,srab,dfloat(ichrg),eeqtmp,cn,qtmp,eesinf,solvation,param,topo,io,eeqgam)
      de = -(etot-eesinf)
    end if
!> write resusts to res type
    res_gff%e_total = etot
    res_gff%gnorm = sqrt(sum(g**2))
    res_gff%e_bond = ebond
    res_gff%e_angl = eangl
    res_gff%e_tors = etors
    res_gff%e_es = ees
    res_gff%e_rep = erep
    res_gff%e_disp = edisp
    res_gff%e_hb = ehb
    res_gff%e_xb = exb
    res_gff%e_batm = ebatm
    res_gff%e_ext = eext
    res_gff%g_hb = ghb
    res_gff%g_born = gborn
    res_gff%g_solv = gsolv
    res_gff%g_shift = gshift
    res_gff%g_sasa = gsasa
    call gemv(xyz,nlist%q,res_gff%dipole)

  end subroutine gfnff_eg

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egbond(i,iat,jat,rab,rij,dri,drj,n,at,xyz,e,g,wcn,topo)
!> dri, drj: derivatives of the bond length estimate rij w.r.t. logCN of iat and jat
!> (gfnffdrab). The gradient through them is not added to g here: dE/dlogCN is added
!> to wcn, see gfnff_logcn_grad.
    implicit none
    !Dummy
    type(TGFFTopology),intent(in) :: topo
    integer,intent(in)   :: i
    integer,intent(in)   :: n
    integer,intent(in)   :: iat
    integer,intent(in)   :: jat
    integer,intent(in)   :: at(n)
    real(wp),intent(in)    :: rab
    real(wp),intent(in)    :: rij
    real(wp),intent(in)    :: dri,drj
    real(wp),intent(in)    :: xyz(3,n)
    real(wp),intent(inout) :: e
    real(wp),intent(inout) :: g(3,n)
    real(wp),intent(inout) :: wcn(n)
    !Stack
    real(wp) :: dr,dum
    real(wp) :: dx,dy,dz
    real(wp) :: yy
    real(wp) :: t4,t5,t6,t8

    t8 = topo%vbond(2,i)
    dr = rab-rij
    dum = topo%vbond(3,i)*exp(-t8*dr**2)
    e = e+dum                      ! bond energy
    yy = 2.0d0*t8*dr*dum
    dx = xyz(1,iat)-xyz(1,jat)
    dy = xyz(2,iat)-xyz(2,jat)
    dz = xyz(3,iat)-xyz(3,jat)
    t4 = yy*(dx/rab)
    t5 = yy*(dy/rab)
    t6 = yy*(dz/rab)
    g(1,iat) = g(1,iat)-t4
    g(2,iat) = g(2,iat)-t5
    g(3,iat) = g(3,iat)-t6
    g(1,jat) = g(1,jat)+t4
    g(2,jat) = g(2,jat)+t5
    g(3,jat) = g(3,jat)+t6
    !> yy = dE/drij
    wcn(iat) = wcn(iat)+yy*dri
    wcn(jat) = wcn(jat)+yy*drj

  end subroutine egbond

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egbond_hb(i,iat,jat,rab,rij,dri,drj,hb_cn,hb_dhh,hb_dbh,n,at,xyz,e,g,wcn,param,topo)
!> dri, drj, wcn as for egbond
    implicit none
    !Dummy
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer,intent(in)   :: i
    integer,intent(in)   :: n
    integer,intent(in)   :: iat
    integer,intent(in)   :: jat
    integer,intent(in)   :: at(n)
    real(wp),intent(in)    :: rab
    real(wp),intent(in)    :: rij
    real(wp),intent(in)    :: dri,drj
    real(wp),intent(in)    :: xyz(3,n)
    real(wp),intent(in)    :: hb_cn(n)
    real(wp),intent(in)    :: hb_dhh(3,n)      !> dCN(x)/dx(x), see dncoord_erf
    real(wp),intent(in)    :: hb_dbh(:,:,:)    !> dCN(H)/dx(B) per A-H bond and partner
    real(wp),intent(inout) :: e
    real(wp),intent(inout) :: g(3,n)
    real(wp),intent(inout) :: wcn(n)
    !Stack
    integer j,k
    integer jA,jH
    integer hbH,hbB,hbA
    real(wp) :: dr,dum
    real(wp) :: dx,dy,dz
    real(wp) :: yy,zz
    real(wp) :: t1,t4,t5,t6,t8

    if (at(iat) .eq. 1) then
      hbH = iat
      hbA = jat
    else if (at(jat) .eq. 1) then
      hbH = jat
      hbA = iat
    else
!      write (stdout,'(10x,"No H-atom found in this bond ",i0,1x,i0)') iat,jat
      return
    end if

    t1 = 1.0-param%vbond_scale
    t8 = (-t1*hb_cn(hbH)+1.0)*topo%vbond(2,i)
    dr = rab-rij
    dum = topo%vbond(3,i)*exp(-t8*dr**2)
    e = e+dum                      ! bond energy
    yy = 2.0d0*t8*dr*dum
    dx = xyz(1,iat)-xyz(1,jat)
    dy = xyz(2,iat)-xyz(2,jat)
    dz = xyz(3,iat)-xyz(3,jat)
    t4 = yy*(dx/rab)
    t5 = yy*(dy/rab)
    t6 = yy*(dz/rab)
    g(1,iat) = g(1,iat)-t4
    g(2,iat) = g(2,iat)-t5
    g(3,iat) = g(3,iat)-t6
    g(1,jat) = g(1,jat)+t4
    g(2,jat) = g(2,jat)+t5
    g(3,jat) = g(3,jat)+t6
    !> yy = dE/drij
    wcn(iat) = wcn(iat)+yy*dri
    wcn(jat) = wcn(jat)+yy*drj
    zz = dum*topo%vbond(2,i)*dr**2*t1
    do j = 1,topo%bond_hb_nr !CN gradient
      jH = topo%bond_hb_AH(2,j)
      jA = topo%bond_hb_AH(1,j)
      if (jH .eq. hbH.and.jA .eq. hbA) then
        g(:,hbH) = g(:,hbH)+hb_dhh(:,hbH)*zz
        do k = 1,topo%bond_hb_Bn(j)
          hbB = topo%bond_hb_B(k,j)
          g(:,hbB) = g(:,hbB)-hb_dbh(:,k,j)*zz
        end do
      end if
    end do

  end subroutine egbond_hb

  subroutine dncoord_erf(nat,at,xyz,rcov,cn,dhh,dbh,thr,topo)
!> HB coordination numbers of the A-H...B partners. Of their derivatives only
!> dCN(x)/dx(x) (dhh(:,x)) and dCN(H)/dx(B) for the partners B of each A-H bond
!> (dbh(:,k,i) for B = bond_hb_B(k,i), zero beyond the cutoff) are used (egbond_hb),
!> so only these are returned, instead of the full 3*nat*nat array.
    implicit none
    !Dummy
    type(TGFFTopology),intent(in) :: topo
    integer,intent(in)   :: nat
    integer,intent(in)   :: at(nat)
    real(wp),intent(in)  :: xyz(3,nat)
    real(wp),intent(in)  :: rcov(:)
    real(wp),intent(out) :: cn(nat)
    real(wp),intent(out) :: dhh(3,nat)
    real(wp),intent(out) :: dbh(:,:,:)
    real(wp),intent(in),optional :: thr
    real(wp) :: cn_thr
    !Stack
    integer  :: i,j
    integer  :: lin,linAH
    integer  :: iat,jat
    integer  :: iA,jA,jH
    integer  :: ati,atj
    real(wp) :: r,r2,rij(3)
    real(wp) :: rcovij
    real(wp) :: dtmp,tmp
    real(wp),parameter :: hlfosqrtpi = 1.0_wp/1.77245385091_wp
    real(wp),parameter :: kn = 27.5_wp
    real(wp),parameter :: rcov_scal = 1.78

    cn = 0._wp
    dhh = 0._wp

    do i = 1,topo%bond_hb_nr
      iat = topo%bond_hb_AH(2,i)
      ati = at(iat)
      iA = topo%bond_hb_AH(1,i)
      do j = 1,topo%bond_hb_Bn(i)
        jat = topo%bond_hb_B(j,i)
        atj = at(jat)
        rij = xyz(:,jat)-xyz(:,iat)
        r2 = sum(rij**2)
        dbh(:,j,i) = 0._wp
        if (r2 .gt. thr) cycle
        r = sqrt(r2)
        rcovij = rcov_scal*(rcov(ati)+rcov(atj))
        tmp = 0.5_wp*(1.0_wp+erf(-kn*(r-rcovij)/rcovij))
        dtmp = -hlfosqrtpi*kn*exp(-kn**2*(r-rcovij)**2/rcovij**2)/rcovij
        cn(iat) = cn(iat)+tmp
        cn(jat) = cn(jat)+tmp
        dhh(:,jat) = dtmp*rij/r+dhh(:,jat)          !> was dcn(:,jat,jat)
        dbh(:,j,i) = -dtmp*rij/r                    !> was dcn(:,jat,iat)
        dhh(:,iat) = -dtmp*rij/r+dhh(:,iat)         !> was dcn(:,iat,iat)
      end do
    end do

  end subroutine dncoord_erf

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egbend(m,j,i,k,n,at,xyz,e,g,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer m,n,at(n)
    integer i,j,k
    real(wp) :: xyz(3,n),g(3,3),e

    real(wp) ::  c0,kijk,va(3),vb(3),vc(3),cosa
    real(wp) ::  dt,ea,dedb(3),dedc(3),rmul2,rmul1,deddt
    real(wp) ::  term1(3),term2(3),rab2,vab(3),vcb(3),rp
    real(wp) ::  rcb2,damp,dampij,damp2ij,dampjk,damp2jk
    real(wp) ::  theta,deda(3),vp(3),et,dij,c1
    real(wp) ::  term3(3),x1sin,x1cos,e1,dphi1,vdc(3)
    real(wp) ::  ddd(3),ddc(3),ddb(3),dda(3),rjl,phi
    real(wp) ::  rij,rijk,phi0,rkl,rjk,dampkl,damp2kl
    real(wp) ::  dampjl,damp2jl,rn

    c0 = topo%vangl(1,m)
    kijk = topo%vangl(2,m)
    va(1:3) = xyz(1:3,i)
    vb(1:3) = xyz(1:3,j)
    vc(1:3) = xyz(1:3,k)
    call vsub(va,vb,vab,3)
    call vsub(vc,vb,vcb,3)
    rab2 = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
    rcb2 = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
    call crprod(vcb,vab,vp)
    rp = vlen(vp)+1.d-14
    call impsc(vab,vcb,cosa)
    cosa = dble(min(1.0d0,max(-1.0d0,cosa)))
    theta = dacos(cosa)

    call gfnffdampa(at(i),at(j),rab2,dampij,damp2ij,param)
    call gfnffdampa(at(k),at(j),rcb2,dampjk,damp2jk,param)
    damp = dampij*dampjk

    if (pi-c0 .lt. 1.d-6) then ! linear
      dt = theta-c0
      ea = kijk*dt**2
      deddt = 2.d0*kijk*dt
    else
      ea = kijk*(cosa-cos(c0))**2
      deddt = 2.0d0*kijk*sin(theta)*(cos(c0)-cosa)
    end if

    e = ea*damp
    call crprod(vab,vp,deda)
    rmul1 = -deddt/(rab2*rp)
    deda = deda*rmul1
    call crprod(vcb,vp,dedc)
    rmul2 = deddt/(rcb2*rp)
    dedc = dedc*rmul2
    dedb = deda+dedc
    term1(1:3) = ea*damp2ij*dampjk*vab(1:3)
    term2(1:3) = ea*damp2jk*dampij*vcb(1:3)
    g(1:3,1) = -dedb(1:3)*damp-term1(1:3)-term2(1:3)
    g(1:3,2) = deda(1:3)*damp+term1(1:3)
    g(1:3,3) = dedc(1:3)*damp+term2(1:3)

  end subroutine egbend

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egbend_nci_mul(j,i,k,c0,fc,n,at,xyz,e,g)
    implicit none
    !Dummy
    integer n,at(n)
    integer i,j,k
    real(wp) ::  c0,fc
    real(wp) ::  xyz(3,n),g(3,3),e
    !Stack
    real(wp) ::  kijk,va(3),vb(3),vc(3),cosa
    real(wp) ::  dt,ea,dedb(3),dedc(3),rmul2,rmul1,deddt
    real(wp) ::  term1(3),term2(3),rab2,vab(3),vcb(3),rp
    real(wp) ::  rcb2,damp,dampij,damp2ij,dampjk,damp2jk
    real(wp) ::  theta,deda(3),vp(3),et,dij,c1
    real(wp) ::  term3(3),x1sin,x1cos,e1,dphi1,vdc(3)
    real(wp) ::  ddd(3),ddc(3),ddb(3),dda(3),rjl,phi
    real(wp) ::  rij,rijk,phi0,rkl,rjk,dampkl,damp2kl
    real(wp) ::  dampjl,damp2jl,rn

    kijk = fc/(cos(0.0d0)-cos(c0))**2
    va(1:3) = xyz(1:3,i)
    vb(1:3) = xyz(1:3,j)
    vc(1:3) = xyz(1:3,k)
    call vsub(va,vb,vab,3)
    call vsub(vc,vb,vcb,3)
    rab2 = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
    rcb2 = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
    call crprod(vcb,vab,vp)
    rp = vlen(vp)+1.d-14
    call impsc(vab,vcb,cosa)
    cosa = dble(min(1.0d0,max(-1.0d0,cosa)))
    theta = dacos(cosa)

    if (pi-c0 .lt. 1.d-6) then     ! linear
      dt = theta-c0
      ea = kijk*dt**2
      deddt = 2.d0*kijk*dt
    else
      ea = kijk*(cosa-cos(c0))**2  ! not linear
      deddt = 2.0d0*kijk*sin(theta)*(cos(c0)-cosa)
    end if

    e = (1.0d0-ea)
    call crprod(vab,vp,deda)
    rmul1 = -deddt/(rab2*rp)
    deda = deda*rmul1
    call crprod(vcb,vp,dedc)
    rmul2 = deddt/(rcb2*rp)
    dedc = dedc*rmul2
    dedb = deda+dedc
    g(1:3,1) = dedb(1:3)
    g(1:3,2) = -deda(1:3)
    g(1:3,3) = -dedc(1:3)

  end subroutine egbend_nci_mul

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egbend_nci(j,i,k,c0,kijk,n,at,xyz,e,g,param)
    implicit none
    !Dummy
    type(TGFFData),intent(in) :: param
    integer n,at(n)
    integer i,j,k
    real(wp) :: c0,kijk
    real(wp) :: xyz(3,n),g(3,3),e
    !Stack
    real(wp) ::  va(3),vb(3),vc(3),cosa
    real(wp) ::  dt,ea,dedb(3),dedc(3),rmul2,rmul1,deddt
    real(wp) ::  term1(3),term2(3),rab2,vab(3),vcb(3),rp
    real(wp) ::  rcb2,damp,dampij,damp2ij,dampjk,damp2jk
    real(wp) ::  theta,deda(3),vp(3),et,dij,c1
    real(wp) ::  term3(3),x1sin,x1cos,e1,dphi1,vdc(3)
    real(wp) ::  ddd(3),ddc(3),ddb(3),dda(3),rjl,phi
    real(wp) ::  rij,rijk,phi0,rkl,rjk,dampkl,damp2kl
    real(wp) ::  dampjl,damp2jl,rn

    va(1:3) = xyz(1:3,i)
    vb(1:3) = xyz(1:3,j)
    vc(1:3) = xyz(1:3,k)
    call vsub(va,vb,vab,3)
    call vsub(vc,vb,vcb,3)
    rab2 = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
    rcb2 = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
    call crprod(vcb,vab,vp)
    rp = vlen(vp)+1.d-14
    call impsc(vab,vcb,cosa)
    cosa = dble(min(1.0d0,max(-1.0d0,cosa)))
    theta = dacos(cosa)

    call gfnffdampa_nci(at(i),at(j),rab2,dampij,damp2ij,param)
    call gfnffdampa_nci(at(k),at(j),rcb2,dampjk,damp2jk,param)
    damp = dampij*dampjk

    if (pi-c0 .lt. 1.d-6) then ! linear
      dt = theta-c0
      ea = kijk*dt**2
      deddt = 2.d0*kijk*dt
    else
      ea = kijk*(cosa-cos(c0))**2
      deddt = 2.0d0*kijk*sin(theta)*(cos(c0)-cosa)
    end if

    e = ea*damp
    call crprod(vab,vp,deda)
    rmul1 = -deddt/(rab2*rp)
    deda = deda*rmul1
    call crprod(vcb,vp,dedc)
    rmul2 = deddt/(rcb2*rp)
    dedc = dedc*rmul2
    dedb = deda+dedc
    term1(1:3) = ea*damp2ij*dampjk*vab(1:3)
    term2(1:3) = ea*damp2jk*dampij*vcb(1:3)
    g(1:3,1) = -dedb(1:3)*damp-term1(1:3)-term2(1:3)
    g(1:3,2) = deda(1:3)*damp+term1(1:3)
    g(1:3,3) = dedc(1:3)*damp+term2(1:3)

  end subroutine egbend_nci

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egtors(m,i,j,k,l,n,at,xyz,e,g,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer m,n,at(n)
    integer i,j,k,l
    real(wp) :: xyz(3,n),g(3,4),e

    real(wp) ::  c0,kijk,va(3),vb(3),vc(3),cosa
    real(wp) ::  dt,ea,dedb(3),dedc(3),rmul2,rmul1,deddt
    real(wp) ::  term1(3),term2(3),rab2,vab(3),vcb(3),rp
    real(wp) ::  rcb2,damp,dampij,damp2ij,dampjk,damp2jk
    real(wp) ::  theta,deda(3),vp(3),et,dij,c1
    real(wp) ::  term3(3),x1sin,x1cos,e1,dphi1,vdc(3)
    real(wp) ::  ddd(3),ddc(3),ddb(3),dda(3),rjl,phi
    real(wp) ::  rij,rijk,phi0,rkl,rjk,dampkl,damp2kl
    real(wp) ::  dampjl,damp2jl,rn

    rn = dble(topo%tlist(5,m))
    phi0 = topo%vtors(1,m)
    if (topo%tlist(5,m) .gt. 0) then
      vab(1:3) = xyz(1:3,i)-xyz(1:3,j)
      vcb(1:3) = xyz(1:3,j)-xyz(1:3,k)
      vdc(1:3) = xyz(1:3,k)-xyz(1:3,l)
      rij = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
      rjk = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
      rkl = vdc(1)*vdc(1)+vdc(2)*vdc(2)+vdc(3)*vdc(3)
      call gfnffdampt(at(i),at(j),rij,dampij,damp2ij,param)
      call gfnffdampt(at(k),at(j),rjk,dampjk,damp2jk,param)
      call gfnffdampt(at(k),at(l),rkl,dampkl,damp2kl,param)
      damp = dampjk*dampij*dampkl
      phi = valijklff(n,xyz,i,j,k,l)
      call dphidr(n,xyz,i,j,k,l,phi,dda,ddb,ddc,ddd)
      dphi1 = phi-phi0
      c1 = rn*dphi1+pi
      x1cos = cos(c1)
      x1sin = sin(c1)
      et = (1.+x1cos)*topo%vtors(2,m)
      dij = -rn*x1sin*topo%vtors(2,m)*damp
      term1(1:3) = et*damp2ij*dampjk*dampkl*vab(1:3)
      term2(1:3) = et*damp2jk*dampij*dampkl*vcb(1:3)
      term3(1:3) = et*damp2kl*dampij*dampjk*vdc(1:3)
      g(1:3,1) = dij*dda(1:3)+term1
      g(1:3,2) = dij*ddb(1:3)-term1+term2
      g(1:3,3) = dij*ddc(1:3)+term3-term2
      g(1:3,4) = dij*ddd(1:3)-term3
      e = et*damp
    else
      vab(1:3) = xyz(1:3,j)-xyz(1:3,i)
      vcb(1:3) = xyz(1:3,j)-xyz(1:3,k)
      vdc(1:3) = xyz(1:3,j)-xyz(1:3,l)
      rij = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
      rjk = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
      rjl = vdc(1)*vdc(1)+vdc(2)*vdc(2)+vdc(3)*vdc(3)
      call gfnffdampt(at(i),at(j),rij,dampij,damp2ij,param)
      call gfnffdampt(at(k),at(j),rjk,dampjk,damp2jk,param)
      call gfnffdampt(at(j),at(l),rjl,dampjl,damp2jl,param)
      damp = dampjk*dampij*dampjl
      phi = omega(n,xyz,i,j,k,l)
      call domegadr(n,xyz,i,j,k,l,phi,dda,ddb,ddc,ddd)
      if (topo%tlist(5,m) .eq. 0) then  ! phi0=0 case
        dphi1 = phi-phi0
        c1 = dphi1+pi
        x1cos = cos(c1)
        x1sin = sin(c1)
        et = (1.+x1cos)*topo%vtors(2,m)
        dij = -x1sin*topo%vtors(2,m)*damp
      else                     ! double min at phi0,-phi0
        et = topo%vtors(2,m)*(cos(phi)-cos(phi0))**2
        dij = 2.*topo%vtors(2,m)*sin(phi)*(cos(phi0)-cos(phi))*damp
      end if
      term1(1:3) = et*damp2ij*dampjk*dampjl*vab(1:3)
      term2(1:3) = et*damp2jk*dampij*dampjl*vcb(1:3)
      term3(1:3) = et*damp2jl*dampij*dampjk*vdc(1:3)
      g(1:3,1) = dij*dda(1:3)-term1
      g(1:3,2) = dij*ddb(1:3)+term1+term2+term3
      g(1:3,3) = dij*ddc(1:3)-term2
      g(1:3,4) = dij*ddd(1:3)-term3
      e = et*damp
    end if

  end subroutine egtors

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  !torsion without distance damping!!! damping is inherint in the HB term
  subroutine egtors_nci_mul(i,j,k,l,rn,phi0,tshift,n,at,xyz,e,g)
    implicit none
    !Dummy
    integer n,at(n)
    integer i,j,k,l
    integer rn
    real(wp) :: phi0,tshift
    real(wp) :: xyz(3,n),g(3,4),e
    !Stack
    real(wp) ::  c0,fc,kijk,va(3),vb(3),vc(3),cosa
    real(wp) ::  dt,ea,dedb(3),dedc(3),rmul2,rmul1,deddt
    real(wp) ::  term1(3),term2(3),rab2,vab(3),vcb(3),rp
    real(wp) ::  rcb2,damp,dampij,damp2ij,dampjk,damp2jk
    real(wp) ::  theta,deda(3),vp(3),et,dij,c1
    real(wp) ::  term3(3),x1sin,x1cos,e1,dphi1,vdc(3)
    real(wp) ::  ddd(3),ddc(3),ddb(3),dda(3),rjl,phi
    real(wp) ::  rij,rijk,rkl,rjk,dampkl,damp2kl
    real(wp) ::  dampjl,damp2jl

    fc = (1.0d0-tshift)/2.0d0
    vab(1:3) = xyz(1:3,i)-xyz(1:3,j)
    vcb(1:3) = xyz(1:3,j)-xyz(1:3,k)
    vdc(1:3) = xyz(1:3,k)-xyz(1:3,l)
    rij = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
    rjk = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
    rkl = vdc(1)*vdc(1)+vdc(2)*vdc(2)+vdc(3)*vdc(3)
    phi = valijklff(n,xyz,i,j,k,l)
    call dphidr(n,xyz,i,j,k,l,phi,dda,ddb,ddc,ddd)
    dphi1 = phi-phi0
    c1 = rn*dphi1+pi
    x1cos = cos(c1)
    x1sin = sin(c1)
    et = (1.+x1cos)*fc+tshift
    dij = -rn*x1sin*fc
    g(1:3,1) = dij*dda(1:3)
    g(1:3,2) = dij*ddb(1:3)
    g(1:3,3) = dij*ddc(1:3)
    g(1:3,4) = dij*ddd(1:3)
    e = et !*damp
  end subroutine egtors_nci_mul

      !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine egtors_nci(i,j,k,l,rn,phi0,fc,n,at,xyz,e,g,param)
    implicit none
    !Dummy
    type(TGFFData),intent(in) :: param
    integer n,at(n)
    integer i,j,k,l
    integer rn
    real(wp) :: phi0,fc
    real(wp) :: xyz(3,n),g(3,4),e
    !Stack
    real(wp) ::  c0,kijk,va(3),vb(3),vc(3),cosa
    real(wp) ::  dt,ea,dedb(3),dedc(3),rmul2,rmul1,deddt
    real(wp) ::  term1(3),term2(3),rab2,vab(3),vcb(3),rp
    real(wp) ::  rcb2,damp,dampij,damp2ij,dampjk,damp2jk
    real(wp) ::  theta,deda(3),vp(3),et,dij,c1
    real(wp) ::  term3(3),x1sin,x1cos,e1,dphi1,vdc(3)
    real(wp) ::  ddd(3),ddc(3),ddb(3),dda(3),rjl,phi
    real(wp) ::  rij,rijk,rkl,rjk,dampkl,damp2kl
    real(wp) ::  dampjl,damp2jl

    vab(1:3) = xyz(1:3,i)-xyz(1:3,j)
    vcb(1:3) = xyz(1:3,j)-xyz(1:3,k)
    vdc(1:3) = xyz(1:3,k)-xyz(1:3,l)
    rij = vab(1)*vab(1)+vab(2)*vab(2)+vab(3)*vab(3)
    rjk = vcb(1)*vcb(1)+vcb(2)*vcb(2)+vcb(3)*vcb(3)
    rkl = vdc(1)*vdc(1)+vdc(2)*vdc(2)+vdc(3)*vdc(3)
    call gfnffdampt_nci(at(i),at(j),rij,dampij,damp2ij,param)
    call gfnffdampt_nci(at(k),at(j),rjk,dampjk,damp2jk,param)
    call gfnffdampt_nci(at(k),at(l),rkl,dampkl,damp2kl,param)
    damp = dampjk*dampij*dampkl
    phi = valijklff(n,xyz,i,j,k,l)
    call dphidr(n,xyz,i,j,k,l,phi,dda,ddb,ddc,ddd)
    dphi1 = phi-phi0
    c1 = rn*dphi1+pi
    x1cos = cos(c1)
    x1sin = sin(c1)
    et = (1.+x1cos)*fc
    dij = -rn*x1sin*fc*damp
    term1(1:3) = et*damp2ij*dampjk*dampkl*vab(1:3)
    term2(1:3) = et*damp2jk*dampij*dampkl*vcb(1:3)
    term3(1:3) = et*damp2kl*dampij*dampjk*vdc(1:3)
    g(1:3,1) = dij*dda(1:3)+term1
    g(1:3,2) = dij*ddb(1:3)-term1+term2
    g(1:3,3) = dij*ddc(1:3)+term3-term2
    g(1:3,4) = dij*ddd(1:3)-term3
    e = et*damp
  end subroutine egtors_nci

!cccccccccccccccccccccccccccccccccccccccccccccc
! damping of bend and torsion for long
! bond distances to allow proper dissociation
!cccccccccccccccccccccccccccccccccccccccccccccc

  subroutine gfnffdampa(ati,atj,r2,damp,ddamp,param)
    implicit none
    type(TGFFData),intent(in) :: param
    integer ati,atj
    real(wp) :: r2,damp,ddamp,rr,rcut
    rcut = param%atcuta*(param%rcov(ati)+param%rcov(atj))**2
    rr = (r2/rcut)**2
    damp = 1.0d0/(1.0d0+rr)
    ddamp = -2.d0*2*rr/(r2*(1.0d0+rr)**2)
  end subroutine gfnffdampa

  subroutine gfnffdampt(ati,atj,r2,damp,ddamp,param)
    implicit none
    type(TGFFData),intent(in) :: param
    integer ati,atj
    real(wp) :: r2,damp,ddamp,rr,rcut
    rcut = param%atcutt*(param%rcov(ati)+param%rcov(atj))**2
    rr = (r2/rcut)**2
    damp = 1.0d0/(1.0d0+rr)
    ddamp = -2.d0*2*rr/(r2*(1.0d0+rr)**2)
  end subroutine gfnffdampt

  subroutine gfnffdampa_nci(ati,atj,r2,damp,ddamp,param)
    implicit none
    type(TGFFData),intent(in) :: param
    integer ati,atj
    real(wp) :: r2,damp,ddamp,rr,rcut
    rcut = param%atcuta_nci*(param%rcov(ati)+param%rcov(atj))**2
    rr = (r2/rcut)**2
    damp = 1.0d0/(1.0d0+rr)
    ddamp = -2.d0*2*rr/(r2*(1.0d0+rr)**2)
  end subroutine gfnffdampa_nci

  subroutine gfnffdampt_nci(ati,atj,r2,damp,ddamp,param)
    implicit none
    type(TGFFData),intent(in) :: param
    integer ati,atj
    real(wp) :: r2,damp,ddamp,rr,rcut
    rcut = param%atcutt_nci*(param%rcov(ati)+param%rcov(atj))**2
    rr = (r2/rcut)**2
    damp = 1.0d0/(1.0d0+rr)
    ddamp = -2.d0*2*rr/(r2*(1.0d0+rr)**2)
  end subroutine gfnffdampt_nci

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
! Ref.: S. Alireza Ghasemi, Albert Hofstetter, Santanu Saha, and Stefan Goedecker
!       PHYSICAL REVIEW B 92, 045131 (2015)
!       Interatomic potentials for ionic systems with density functional accuracy
!       based on charge densities obtained by a neural network
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  subroutine goed_gfnff(single,n,at,r,chrg,eeqtmp,cn,q,es,gbsa,param,topo,io,gam)
    use iso_c_binding,only:c_loc,c_intptr_t
    use iso_fortran_env,only:int64
    implicit none
    character(len=*),parameter :: source = 'gfnff_eg_goed'
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    logical,intent(in)  :: single     !> real*4 flag for solver
    integer,intent(in)  :: n          !> number of atoms
    integer,intent(in)  :: at(n)      !> ordinal numbers
    real(wp),intent(in)  :: r(n*(n+1)/2)       !> dist
    real(wp),intent(in)  :: chrg       !> total charge on system
    real(wp),intent(in)  :: cn(n)      !> CN
    real(wp),intent(out) :: q(n)       !> output charges
    real(wp),intent(out) :: es         !> ES energy
    real(wp),intent(out) :: eeqtmp(n*(n+1)/2)   !> erf(gammij*r) of the pairs, for the gradient
    type(TBorn),allocatable,intent(in) :: gbsa    !> solvation object
    integer,intent(out) :: io   !> return status
    real(wp),intent(in) :: gam(n*(n+1)/2)   !> gammij of the pairs, see gfnff_eg
    !> LOCAL
    integer :: m,i,j,ii,ij,lda,off
    integer :: io1,io2
    integer(int64) :: asize
    integer(c_intptr_t) :: addr
    integer,allocatable :: ipiv(:)
    real(wp) :: gammij,tsqrt2pi,r2,tmp
    real(wp),allocatable,target :: abuf(:)
    real(wp),allocatable :: x(:)
!>  parameter
    parameter(tsqrt2pi=0.797884560802866_wp)
    logical :: exitRun,full

    io = 0  !> return status
    io1 = 0
    io2 = 0

!> # atoms + chrg constrain + frag constrain
    m = n+topo%nfrag

    !> The matrix A is m by m in abuf, from element off+1 on, with its columns lda
    !> numbers apart: lda is a multiple of 8 and off is such that A(1,1) lies on a 64
    !> byte boundary (allocate gives 16), so every column starts on one. The
    !> factorization takes about 15% less time than with a matrix that lies as it comes.
    lda = 8*((m+7)/8)
    asize = int(lda,int64)*int(m,int64)
    allocate (abuf(asize+7),x(m),ipiv(m))
    addr = transfer(c_loc(abuf(1)),addr)
    off = int(modulo(-addr,64_c_intptr_t)/8)

!>  setup RHS
    do i = 1,n
      x(i) = topo%chieeq(i)+param%cnf(at(i))*sqrt(cn(i))
    end do

    !> The factorization and the solve below read the upper triangle of A only. The
    !> lower one is filled where all of A is used: for the single precision copy.
    !> Otherwise neither the lower triangle is set nor all of A is zeroed first (the
    !> rows of the atoms set every element of the upper triangle of their block), and
    !> the Born matrix is added to the upper triangle only.
    full = single

    call eeq_charges(abuf(off+1))
    deallocate (abuf,x)

    exitRun = (io1 /= 0).or.(io2 /= 0)
    if (exitRun) then
      write (stdout,'("Solving linear equations failed ",a)') source
      return
    end if

    if (n .eq. 1) q(1) = chrg

!> energy
    es = 0.0_wp
    do i = 1,n
      ii = i*(i-1)/2
      do j = 1,i-1
        ij = ii+j
        tmp = eeqtmp(ij)
        es = es+q(i)*q(j)*tmp/r(ij)
      end do
      es = es-q(i)*(topo%chieeq(i)+param%cnf(at(i))*sqrt(cn(i))) &
     &        +q(i)*q(i)*0.5d0*(topo%gameeq(i)+tsqrt2pi/sqrt(topo%alpeeq(i)))
    end do

  contains

    !> Sets A up (and the rest of x), factorizes it and solves for the charges q.
    subroutine eeq_charges(A)
      real(wp),intent(inout) :: A(lda,m)
      real(sp),allocatable :: A4(:,:),x4(:)
      integer :: i,j,k
      logical :: again,lib

      !> Once is enough, unless the factorization hands a matrix with numbers that are
      !> not finite back: then A is set up again for LAPACK itself (lib), so that such
      !> a matrix gives what it gave before.
      lib = .false.
      do
        if (full) then
          A = 0
        else
          A(:,n+1:m) = 0
        end if
!> setup A matrix
        !> (rows in turn to the threads: the work of a row grows with its number)
        !$omp parallel default(none) &
        !$omp shared(topo,n,r,eeqtmp,A,at,gam,full) &
        !$omp private(i,j,k)
        !$omp do schedule(static,1)
        do i = 1,n
          A(i,i) = tsqrt2pi/sqrt(topo%alpeeq(i))+topo%gameeq(i) ! J of i
          k = i*(i-1)/2
          if (i .gt. 1) then
            !> row of atom i: erf(gammij*r)/r for all j < i, with gammij from the
            !> neighbour list (same values as from a loop over the pairs)
            call gfnff_k_eeq_row(i-1,gam(k+1),r(k+1),eeqtmp(k+1),A(1,i))
            if (full) then
              do j = 1,i-1
                A(i,j) = A(j,i)
              end do
            end if
          end if
        end do
        !$omp enddo
        !$omp end parallel

!> fragment charge constrain
        do i = 1,topo%nfrag
          x(n+i) = topo%qfrag(i)
          do j = 1,n
            if (topo%fraglist(j) .eq. i) then
              A(n+i,j) = 1
              A(j,n+i) = 1
            end if
          end do
        end do

#ifdef WITH_GBSA
        if (allocated(gbsa)) then
          !> (only the upper triangle of bornMat is set: the kernels write no other part,
          !> and the matrix update makes is symmetric bit for bit, so for the lower
          !> triangle of A the mirrored element is the same number)
          if (full) then
            do i = 1,n
              A(1:i,i) = A(1:i,i)+gbsa%bornMat(1:i,i)
              do j = 1,i-1
                A(i,j) = A(i,j)+gbsa%bornMat(j,i)
              end do
            end do
          else
            do i = 1,n
              A(1:i,i) = A(1:i,i)+gbsa%bornMat(1:i,i)
            end do
          end if
        end if
#endif

        if (single) exit
        again = dsytrf_upper_wrap(m,A,lda,ipiv,io1,lib)
        if (.not.again) exit
        lib = .true.
      end do

      if (single) then
        allocate (A4(m,m),x4(m))
        A4 = A(1:m,1:m)
        x4 = x
        call ssytrf_wrap(a4,ipiv,io1)
        call sytrs_wrap(a4,x4,ipiv,io2)
        q(1:n) = x4(1:n)
      else
        call dsytrs_upper_wrap(m,A,lda,ipiv,x,io2)
        q(1:n) = x(1:n)
      end if
    end subroutine eeq_charges

  end subroutine goed_gfnff

!ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
! HB energy and analytical gradient
!ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc

  pure elemental function hbpow(x,a) result(y)
!> x**a for the distance damping of the HB and XB terms. The exponent (hbalp) is 6 in
!> GFN-FF, for which three multiplications replace the pow() call.
    real(wp),intent(in) :: x,a
    real(wp) :: y
    if (a .eq. 6.0_wp) then
      y = x*x
      y = y*y*y
    else
      y = x**a
    end if
  end function hbpow

  subroutine gfnff_hbq_update(n,qa,param,nlist)
!> The HB terms scale with exp(hbst*q)/(exp(hbst*q)+hbsf) of the hydrogen and with
!> exp(-hbst*q)/(exp(-hbst*q)+hbsf) of A and B, where q are the topology charges. They
!> were evaluated in every HB term (three exponentials each); nlist%hbq keeps them per
!> atom and is only recomputed if the charges change.
    implicit none
    integer,intent(in) :: n
    real(wp),intent(in) :: qa(n)
    type(TGFFData),intent(in) :: param
    type(TGFFNeighbourList),intent(inout) :: nlist
    integer :: i
    real(wp) :: ex1,ex2
    if (allocated(nlist%hbqref)) then
      if (size(nlist%hbqref) .eq. n) then
        if (all(nlist%hbqref(1:n) .eq. qa(1:n))) return
      end if
      deallocate (nlist%hbqref,nlist%hbq)
    end if
    allocate (nlist%hbq(2,n),nlist%hbqref(n))
    nlist%hbqref(1:n) = qa(1:n)
    do i = 1,n
      ex1 = exp(param%hbst*qa(i))
      ex2 = ex1+param%hbsf
      nlist%hbq(1,i) = ex1/ex2
      ex1 = exp(-param%hbst*qa(i))
      ex2 = ex1+param%hbsf
      nlist%hbq(2,i) = ex1/ex2
    end do
  end subroutine gfnff_hbq_update

!> subroutine for case 1: A...H...B
  subroutine abhgfnff_eg1(n,A,B,H,at,xyz,q,srab,energy,gdr,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer A,B,H,n,at(n)
    real(wp) :: xyz(3,n),energy,gdr(3,3)
    real(wp) :: q(2,n)   !> charge factors of H (1) and of A/B (2), see gfnff_hbq_update
    real(wp) :: srab(n*(n+1)/2)    ! dist

    real(wp) :: outl,dampl,damps,rdamp,damp,dd24a,dd24b
    real(wp) :: ratio1,ratio2,ratio3
    real(wp) :: xm,ym,zm
    real(wp) :: rab,rah,rbh,rab2,rah2,rbh2,rah4,rbh4
    real(wp) :: drah(3),drbh(3),drab(3),drm(3)
    real(wp) :: dg(3),dga(3),dgb(3),dgh(3)
    real(wp) :: ga(3),gb(3),gh(3)
    real(wp) :: gi,denom,ratio,tmp,qhoutl,radab,rahprbh
    real(wp) :: ex1a,ex2a,ex1b,ex2b,ex1h,ex2h,expo
    real(wp) :: bas,aci
    real(wp) :: eabh
    real(wp) :: aterm,rterm,dterm,sterm
    real(wp) :: qa,qb,qh
    real(wp) :: ca(2),cb(2)
    real(wp) :: gqa,gqb,gqh
    real(wp) :: caa,cbb
    real(wp) :: shortcut

    integer i,j,ij,lina
    lina(i,j) = min(i,j)+max(i,j)*(max(i,j)-1)/2

    gdr = 0
    energy = 0

    call hbonds(A,B,ca,cb,param,topo)

!> distances A-B, A-H, B-H
    ij = lina(A,B)
    rab = srab(ij)
    ij = lina(A,H)
    rah = srab(ij)
    ij = lina(B,H)
    rbh = srab(ij)

    rahprbh = rah+rbh+1.d-12
    radab = param%rad(at(A))+param%rad(at(B))

!     out-of-line damp
    expo = (param%hbacut/radab)*(rahprbh/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow

!> the distance vectors and the squared distances (see srab in gfnff_eg), formed
!> after the return: many terms leave there
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)
    rab2 = ((drab(1)*drab(1))+(drab(2)*drab(2)))+(drab(3)*drab(3))
    drah(1:3) = xyz(1:3,A)-xyz(1:3,H)
    rah2 = ((drah(1)*drah(1))+(drah(2)*drah(2)))+(drah(3)*drah(3))
    drbh(1:3) = xyz(1:3,B)-xyz(1:3,H)
    rbh2 = ((drbh(1)*drbh(1))+(drbh(2)*drbh(2)))+(drbh(3)*drbh(3))

    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!     long damping
    ratio1 = hbpow(rab2/param%hblongcut,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!     short damping
    shortcut = param%hbscut*radab
    ratio3 = hbpow(shortcut/rab2,param%hbalp)
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    rdamp = damp/rab2/rab

!     charge scaled terms of H, A and B (tabulated per atom, see gfnff_hbq_update)
    qh = q(1,H)
    qa = q(2,A)
    qb = q(2,B)

!     donor-acceptor term
    rah4 = rah2*rah2
    rbh4 = rbh2*rbh2
    denom = 1.d0/(rah4+rbh4)

    caa = qa*ca(1)
    cbb = qb*cb(1)
    qhoutl = qh*outl

    bas = (caa*rah4+cbb*rbh4)*denom
    aci = (cb(2)*rah4+ca(2)*rbh4)*denom

!     energy
    rterm = -aci*rdamp*qhoutl
    energy = bas*rterm

!     gradient

    aterm = -aci*bas*rdamp*qh
    sterm = -rdamp*bas*qhoutl
    dterm = -aci*bas*qhoutl

    tmp = denom*denom*4.0d0
    dd24a = rah2*rbh4*tmp
    dd24b = rbh2*rah4*tmp

!     donor-acceptor part: bas
    gi = (caa-cbb)*dd24a*rterm
    ga(1:3) = gi*drah(1:3)
    gi = (cbb-caa)*dd24b*rterm
    gb(1:3) = gi*drbh(1:3)
    gh(1:3) = -ga(1:3)-gb(1:3)

!     donor-acceptor part: aci
    gi = (cb(2)-ca(2))*dd24a
    dga(1:3) = gi*drah(1:3)*sterm
    ga(1:3) = ga(1:3)+dga(1:3)

    gi = (ca(2)-cb(2))*dd24b
    dgb(1:3) = gi*drbh(1:3)*sterm
    gb(1:3) = gb(1:3)+dgb(1:3)

    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!     damping part rab
    gi = rdamp*(-(2.d0*param%hbalp*ratio1/(1+ratio1))+(2.d0*param%hbalp*ratio3/(1+ratio3))-3.d0)/rab2
    dg(1:3) = gi*drab(1:3)*dterm
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!     out of line term: rab
    gi = aterm*2.d0*ratio2*expo*rahprbh/(1+ratio2)**2/(rahprbh-rab)/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!     out of line term: rah,rbh
    tmp = -2.d0*aterm*ratio2*expo/(1+ratio2)**2/(rahprbh-rab)
    dga(1:3) = drah(1:3)*tmp/rah
    ga(1:3) = ga(1:3)+dga(1:3)
    dgb(1:3) = drbh(1:3)*tmp/rbh
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!     move gradients into place
    gdr(1:3,1) = ga(1:3)
    gdr(1:3,2) = gb(1:3)
    gdr(1:3,3) = gh(1:3)

  end subroutine abhgfnff_eg1

!subroutine for case 2: A-H...B including orientation of neighbors at B
  subroutine abhgfnff_eg2new(n,A,B,H,at,xyz,q,srab,energy,gdr,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer A,B,H,n,at(n)
    real(wp) :: xyz(3,n),energy,gdr(3,n)
    real(wp) :: q(2,n)   !> charge factors of H (1) and of A/B (2), see gfnff_hbq_update
    real(wp) :: srab(n*(n+1)/2)    ! dist

    real(wp) :: outl,dampl,damps,rdamp,damp
    real(wp) :: ddamp,rabdamp,rbhdamp
    real(wp) :: ratio1,ratio2,ratio2_nb(hbmxnb),ratio3
    real(wp) :: xm,ym,zm
    real(wp) :: rab,rah,rbh,rab2,rah2,rbh2,rah4,rbh4
    real(wp) :: ranb(hbmxnb),ranb2(hbmxnb),rbnb(hbmxnb),rbnb2(hbmxnb)
    real(wp) :: drah(3),drbh(3),drab(3),drm(3)
    real(wp) :: dranb(3,hbmxnb),drbnb(3,hbmxnb)
    real(wp) :: dg(3),dga(3),dgb(3),dgh(3),dgnb(3)
    real(wp) :: ga(3),gb(3),gh(3),gnb(3,hbmxnb)
    real(wp) :: denom,ratio,qhoutl,radab
    real(wp) :: gi,gi_nb(hbmxnb)
    real(wp) :: tmp1,tmp2(hbmxnb)
    real(wp) :: rahprbh,ranbprbnb(hbmxnb)
    real(wp) :: ex1a,ex2a,ex1b,ex2b,ex1h,ex2h,expo,expo_nb(hbmxnb)
    real(wp) :: eabh
    real(wp) :: aterm,dterm,nbterm
    real(wp) :: qa,qb,qh
    real(wp) :: ca(2),cb(2)
    real(wp) :: gqa,gqb,gqh
    real(wp) :: shortcut
    real(wp) :: const
    real(wp) :: outl_nb(hbmxnb),outl_nb_tot
    real(wp) :: hbnbcut_save
    logical mask_nb(hbmxnb)

!     proportion between Rbh und Rab distance dependencies
    real(wp) :: p_bh
    real(wp) :: p_ab

    integer i,j,ij,lina,nbb
    lina(i,j) = min(i,j)+max(i,j)*(max(i,j)-1)/2

    p_bh = 1.d0+param%hbabmix
    p_ab = -param%hbabmix

    !> gdr is zero on entry (kept so by the caller); only A, B, H and the neighbours
    !> of B are written
    energy = 0

    call hbonds(A,B,ca,cb,param,topo)

    nbb = topo%nb(20,B)
!     Neighbours of B
    do i = 1,nbb
!        compute distances
      dranb(1:3,i) = xyz(1:3,A)-xyz(1:3,topo%nb(i,B))
      drbnb(1:3,i) = xyz(1:3,B)-xyz(1:3,topo%nb(i,B))
!        A-nb(B) distance
      ranb2(i) = sum(dranb(1:3,i)**2)
      ranb(i) = sqrt(ranb2(i))
!        B-nb(B) distance
      rbnb2(i) = sum(drbnb(1:3,i)**2)
      rbnb(i) = sqrt(rbnb2(i))
    end do

!> distances A-B, A-H, B-H
    ij = lina(A,B)
    rab = srab(ij)
    ij = lina(A,H)
    rah = srab(ij)
    ij = lina(B,H)
    rbh = srab(ij)

    rahprbh = rah+rbh+1.d-12
    radab = param%rad(at(A))+param%rad(at(B))

!     out-of-line damp: A-H...B
    expo = (param%hbacut/radab)*(rahprbh/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow

!> the distance vectors and the squared distances (see srab in gfnff_eg), formed
!> after the return: many terms leave there
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)
    rab2 = ((drab(1)*drab(1))+(drab(2)*drab(2)))+(drab(3)*drab(3))
    drah(1:3) = xyz(1:3,A)-xyz(1:3,H)
    rah2 = ((drah(1)*drah(1))+(drah(2)*drah(2)))+(drah(3)*drah(3))
    drbh(1:3) = xyz(1:3,B)-xyz(1:3,H)
    rbh2 = ((drbh(1)*drbh(1))+(drbh(2)*drbh(2)))+(drbh(3)*drbh(3))

    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!     out-of-line damp: A...nb(B)-B
    if (at(B) .eq. 7.and.topo%nb(20,B) .eq. 1) then
      hbnbcut_save = 2.0
    else
      hbnbcut_save = param%hbnbcut
    end if
    do i = 1,nbb
      ranbprbnb(i) = ranb(i)+rbnb(i)+1.d-12
      expo_nb(i) = (hbnbcut_save/radab)*(ranbprbnb(i)/rab-1.d0)
      ratio2_nb(i) = exp(-expo_nb(i))**(1.0)
      outl_nb(i) = (2.d0/(1.d0+ratio2_nb(i)))-1.0d0
    end do
    outl_nb_tot = product(outl_nb(1:nbb))

!     long damping
    ratio1 = hbpow(rab2/param%hblongcut,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!     short damping
    shortcut = param%hbscut*radab
    ratio3 = hbpow(shortcut/rab2,param%hbalp)
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    ddamp = (-2.d0*param%hbalp*ratio1/(1.d0+ratio1))+(2.d0*param%hbalp*ratio3/(1.d0+ratio3))
    rbhdamp = damp*((p_bh/rbh2/rbh))
    rabdamp = damp*((p_ab/rab2/rab))
    rdamp = rbhdamp+rabdamp

!     charge scaled terms of H, A and B (tabulated per atom, see gfnff_hbq_update)
    qh = q(1,H)
    qa = q(2,A)
    qb = q(2,B)

    qhoutl = qh*outl*outl_nb_tot

!     constant values, no gradient
    const = ca(2)*qa*cb(1)*qb*param%xhaci_globabh

!     energy
    energy = -rdamp*qhoutl*const

!     gradient

    aterm = -rdamp*qh*outl_nb_tot*const
    nbterm = -rdamp*qh*outl*const
    dterm = -qhoutl*const

!------------------------------------------------------------------------------
!     damping part: rab
    gi = ((rabdamp+rbhdamp)*ddamp-3.d0*rabdamp)/rab2
    gi = gi*dterm
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = dg(1:3)
    gb(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!     damping part: rbh
    gi = -3.d0*rbhdamp/rbh2
    gi = gi*dterm
    dg(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dg(1:3)
    gh(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!     angular A-H...B term
!------------------------------------------------------------------------------
!     out of line term: rab
    tmp1 = -2.d0*aterm*ratio2*expo/(1+ratio2)**2/(rahprbh-rab)
    gi = -tmp1*rahprbh/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!     out of line term: rah,rbh
    gi = tmp1/rah
    dga(1:3) = gi*drah(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = tmp1/rbh
    dgb(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!------------------------------------------------------------------------------
!     angular A...nb(B)-B term
!------------------------------------------------------------------------------
!     out of line term: rab
    mask_nb = .true.
    do i = 1,nbb
      mask_nb(i) = .false.
      tmp2(i) = 2.d0*nbterm*product(outl_nb(1:nbb),mask_nb(1:nbb))*ratio2_nb(i)*expo_nb(i)/&
               & (1+ratio2_nb(i))**2/(ranbprbnb(i)-rab)
      gi_nb(i) = -tmp2(i)*ranbprbnb(i)/rab2
      dg(1:3) = gi_nb(i)*drab(1:3)
      ga(1:3) = ga(1:3)+dg(1:3)
      gb(1:3) = gb(1:3)-dg(1:3)
      mask_nb = .true.
    end do

!     out of line term: ranb,rbnb
    do i = 1,nbb
      gi_nb(i) = tmp2(i)/ranb(i)
      dga(1:3) = gi_nb(i)*dranb(1:3,i)
      ga(1:3) = ga(1:3)+dga(1:3)
      gi_nb(i) = tmp2(i)/rbnb(i)
      dgb(1:3) = gi_nb(i)*drbnb(1:3,i)
      gb(1:3) = gb(1:3)+dgb(1:3)
      dgnb(1:3) = -dga(1:3)-dgb(1:3)
      gnb(1:3,i) = dgnb(1:3)
    end do

!------------------------------------------------------------------------------
    if (nbb .lt. 1) then
      gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
      gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
      gdr(1:3,H) = gdr(1:3,H)+gh(1:3)
      return
    end if

!------------------------------------------------------------------------------
!     move gradients into place
    gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
    gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
    gdr(1:3,H) = gdr(1:3,H)+gh(1:3)
    do i = 1,nbb
      gdr(1:3,topo%nb(i,B)) = gdr(1:3,topo%nb(i,B))+gnb(1:3,i)
    end do

  end subroutine abhgfnff_eg2new

!========================================================================================!
!> The results of gfnff_k_hb2 (st = 2: energy e(i), gradients gk(:,i)) of the entries
!> whose number of neighbours of B has not been compared yet are compared with those of
!> abhgfnff_eg2new, bit for bit after both are placed as the HB loop of gfnff_eg places
!> them, and the outcome is recorded in hb2kstate (by the number of neighbours, for the
!> rest of the process); the entries of a number that did not match get st = 0 (the
!> loop calls the routine for them). Some exponentials of the routine come from the
!> vector code the compiler made of its loop over the neighbours (see gfnff_kernels.c):
!> the kernel reproduces the default build, and other builds keep the routine.
  subroutine hb2_kernel_check(n,at,xyz,srab,param,topo,nlist,st,e,gk)
    use iso_fortran_env,only:int64
    implicit none
    integer,intent(in) :: n,at(n)
    real(wp),intent(in) :: xyz(3,n),srab(n*(n+1)/2)
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    type(TGFFNeighbourList),intent(in) :: nlist
    integer,intent(inout) :: st(:)
    real(wp),intent(in) :: e(:),gk(:,:)
    integer :: i,j,k,l,m,nbb,state,inb,ntch
    integer :: seen(0:hbmxnb),bad(0:hbmxnb),tch(3+hbmxnb)
    real(wp) :: etmp
    real(wp),allocatable :: gr(:,:),gq(:,:)
    logical :: same

    seen = 0
    bad = 0
    do i = 1,size(st)
      if (st(i) .ne. 2) cycle
      k = nlist%hblist2(2,i)
      nbb = topo%nb(20,k)
      !$omp atomic read
      state = hb2kstate(nbb)
      if (state .eq. 1) cycle
      if (state .lt. 0) then
        st(i) = 0
        cycle
      end if
      if (.not.allocated(gr)) then
        allocate (gr(3,n),gq(3,n))
        gr = 0.0_wp
        gq = 0.0_wp
      end if
      j = nlist%hblist2(1,i)
      l = nlist%hblist2(3,i)
      call abhgfnff_eg2new(n,j,k,l,at,xyz,nlist%hbq,srab,etmp,gr,param,topo)
      gq(1:3,j) = gq(1:3,j)+gk(1:3,i)
      gq(1:3,k) = gq(1:3,k)+gk(4:6,i)
      gq(1:3,l) = gq(1:3,l)+gk(7:9,i)
      do inb = 1,nbb
        gq(1:3,topo%nb(inb,k)) = gq(1:3,topo%nb(inb,k))+gk(7+3*inb:9+3*inb,i)
      end do
      tch(1:3) = [j,k,l]
      ntch = 3+nbb
      tch(4:ntch) = topo%nb(1:nbb,k)
      same = transfer(etmp,1_int64) .eq. transfer(e(i),1_int64)
      do m = 1,ntch
        same = same.and.all(transfer(gr(1:3,tch(m)),[1_int64],3) .eq. &
           &                transfer(gq(1:3,tch(m)),[1_int64],3))
      end do
      do m = 1,ntch
        gr(1:3,tch(m)) = 0.0_wp
        gq(1:3,tch(m)) = 0.0_wp
      end do
      seen(nbb) = 1
      if (.not.same) bad(nbb) = 1
    end do
    if (all(seen .eq. 0)) return
    !$omp critical (gfnff_hb2kstate)
    do nbb = 0,hbmxnb
      if (seen(nbb) .eq. 0) cycle
      !$omp atomic read
      state = hb2kstate(nbb)
      if (bad(nbb) .ne. 0) then
        state = -1
      else if (state .eq. 0) then
        state = 1
      end if
      !$omp atomic write
      hb2kstate(nbb) = state
    end do
    !$omp end critical (gfnff_hb2kstate)
    if (all(bad .eq. 0)) return
    do i = 1,size(st)
      if (st(i) .ne. 2) cycle
      if (bad(topo%nb(20,nlist%hblist2(2,i))) .ne. 0) st(i) = 0
    end do
  end subroutine hb2_kernel_check

!> subroutine for case 2: A-H...B including LP position
  subroutine abhgfnff_eg2_rnr(n,A,B,H,at,xyz,q,srab,energy,gdr,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer A,B,H,n,at(n)
    real(wp) :: xyz(3,n),energy,gdr(3,n)
    real(wp) :: q(2,n)   !> charge factors of H (1) and of A/B (2), see gfnff_hbq_update
    real(wp) :: srab(n*(n+1)/2)    !> dist

    real(wp) :: outl,dampl,damps,rdamp,damp
    real(wp) :: ddamp,rabdamp,rbhdamp
    real(wp) :: ratio1,ratio2,ratio2_lp,ratio2_nb(hbmxnb),ratio3
    real(wp) :: xm,ym,zm
    real(wp) :: rab,rah,rbh,rab2,rah2,rbh2,rah4,rbh4
    real(wp) :: ranb(hbmxnb),ranb2(hbmxnb),rbnb(hbmxnb),rbnb2(hbmxnb)
    real(wp) :: drah(3),drbh(3),drab(3),drm(3),dralp(3),drblp(3)
    real(wp) :: dranb(3,hbmxnb),drbnb(3,hbmxnb)
    real(wp) :: dg(3),dga(3),dgb(3),dgh(3),dgnb(3)
    real(wp) :: ga(3),gb(3),gh(3),gnb(3,hbmxnb),gnb_lp(3),glp(3)
    real(wp) :: denom,ratio,qhoutl,radab
    real(wp) :: gi,gi_nb(hbmxnb)
    real(wp) :: tmp1,tmp2(hbmxnb),tmp3
    real(wp) :: rahprbh,ranbprbnb(hbmxnb)
    real(wp) :: ex1a,ex2a,ex1b,ex2b,ex1h,ex2h,expo,expo_lp,expo_nb(hbmxnb)
    real(wp) :: eabh
    real(wp) :: aterm,dterm,nbterm,lpterm
    real(wp) :: qa,qb,qh
    real(wp) :: ca(2),cb(2)
    real(wp) :: gqa,gqb,gqh
    real(wp) :: shortcut
    real(wp) :: const
    real(wp) :: outl_nb(hbmxnb),outl_nb_tot,outl_lp
    real(wp) :: vector(3),vnorm
    real(wp) :: gii(3,3)
    real(wp) :: unit_vec(3)
    real(wp) :: drnb(3,hbmxnb)
    real(wp) :: lp(3)   !> lonepair position
    real(wp) :: lp_dist !> distance parameter between B and lonepair
    real(wp) :: ralp,ralp2,rblp,rblp2,ralpprblp
    logical mask_nb(hbmxnb)

!> proportion between Rbh und Rab distance dependencies
    real(wp) :: p_bh
    real(wp) :: p_ab
!> lone-pair out-of-line damping
    real(wp) :: hblpcut

    integer i,j,ij,lina,nbb
    lina(i,j) = min(i,j)+max(i,j)*(max(i,j)-1)/2

    p_bh = 1.d0+param%hbabmix
    p_ab = -param%hbabmix

    !> gdr is zero on entry (kept so by the caller); only A, B, H and the neighbours
    !> of B are written
    energy = 0
    vector = 0
    lp_dist = 0.50-0.018*param%repz(at(B))
    hblpcut = 56

    call hbonds(A,B,ca,cb,param,topo)

    nbb = topo%nb(20,B)
!> Neighbours of B
    do i = 1,nbb
!> compute distances
      dranb(1:3,i) = xyz(1:3,A)-xyz(1:3,topo%nb(i,B))
      drbnb(1:3,i) = xyz(1:3,B)-xyz(1:3,topo%nb(i,B))
!> A-nb(B) distance
      ranb2(i) = sum(dranb(1:3,i)**2)
      ranb(i) = sqrt(ranb2(i))
!> B-nb(B) distance
      rbnb2(i) = sum(drbnb(1:3,i)**2)
      rbnb(i) = sqrt(rbnb2(i))
    end do

!> Neighbours of B
    do i = 1,nbb
      drnb(1:3,i) = xyz(1:3,topo%nb(i,B))-xyz(1:3,B)
      vector = vector+drnb(1:3,i)
    end do

    vnorm = norm2(vector)
!> lonepair coordinates
    if (vnorm .gt. 1.d-10) then
      lp = xyz(1:3,B)-lp_dist*(vector/vnorm)
    else
      lp = xyz(1:3,B)
      nbb = 0
    end if

!> distances A-B, A-H, B-H
    ij = lina(A,B)
    rab = srab(ij)
    ij = lina(A,H)
    rah = srab(ij)
    ij = lina(B,H)
    rbh = srab(ij)

    rahprbh = rah+rbh+1.d-12
    radab = param%rad(at(A))+param%rad(at(B))

!> out-of-line damp: A-H...B
    expo = (param%hbacut/radab)*(rahprbh/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow

!> the distance vectors and the squared distances (see srab in gfnff_eg), formed
!> after the return: many terms leave there
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)
    rab2 = ((drab(1)*drab(1))+(drab(2)*drab(2)))+(drab(3)*drab(3))
    drah(1:3) = xyz(1:3,A)-xyz(1:3,H)
    rah2 = ((drah(1)*drah(1))+(drah(2)*drah(2)))+(drah(3)*drah(3))
    drbh(1:3) = xyz(1:3,B)-xyz(1:3,H)
    rbh2 = ((drbh(1)*drbh(1))+(drbh(2)*drbh(2)))+(drbh(3)*drbh(3))

    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!> out-of-line damp: A...LP-B
    rblp2 = sum((xyz(1:3,B)-lp(1:3))**2)
    rblp = sqrt(rblp2)
    ralp2 = sum((xyz(1:3,A)-lp(1:3))**2)
    ralp = sqrt(ralp2)
    ralpprblp = ralp+rblp+1.d-12
    expo_lp = (hblpcut/radab)*(ralpprblp/rab-1.d0)
    ratio2_lp = exp(expo_lp)
    outl_lp = 2.d0/(1.d0+ratio2_lp)

!> out-of-line damp: A...nb(B)-B
    do i = 1,nbb
      ranbprbnb(i) = ranb(i)+rbnb(i)+1.d-12
      expo_nb(i) = (param%hbnbcut/radab)*(ranbprbnb(i)/rab-1.d0)
      ratio2_nb(i) = exp(-expo_nb(i))**(1.0)
      outl_nb(i) = (2.d0/(1.d0+ratio2_nb(i)))-1.0d0
    end do
    outl_nb_tot = product(outl_nb(1:nbb))

!> long range damping
    ratio1 = hbpow(rab2/param%hblongcut,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!> short range damping
    shortcut = param%hbscut*radab
    ratio3 = hbpow(shortcut/rab2,param%hbalp)
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    ddamp = (-2.d0*param%hbalp*ratio1/(1.d0+ratio1))+(2.d0*param%hbalp*ratio3/(1.d0+ratio3))
    rbhdamp = damp*((p_bh/rbh2/rbh))
    rabdamp = damp*((p_ab/rab2/rab))
    rdamp = rbhdamp+rabdamp

!     charge scaled terms of H, A and B (tabulated per atom, see gfnff_hbq_update)
    qh = q(1,H)
    qa = q(2,A)
    qb = q(2,B)

    qhoutl = qh*outl*outl_nb_tot*outl_lp

!> constant values, no gradient
    const = ca(2)*qa*cb(1)*qb*param%xhaci_globabh

!> energy
    energy = -rdamp*qhoutl*const

!> gradient
    dralp(1:3) = xyz(1:3,A)-lp(1:3)
    drblp(1:3) = xyz(1:3,B)-lp(1:3)

    aterm = -rdamp*qh*outl_nb_tot*outl_lp*const
    nbterm = -rdamp*qh*outl*outl_lp*const
    lpterm = -rdamp*qh*outl*outl_nb_tot*const
    dterm = -qhoutl*const

!------------------------------------------------------------------------------
!> damping part: rab
    gi = ((rabdamp+rbhdamp)*ddamp-3.d0*rabdamp)/rab2
    gi = gi*dterm
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = dg(1:3)
    gb(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> damping part: rbh
    gi = -3.d0*rbhdamp/rbh2
    gi = gi*dterm
    dg(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dg(1:3)
    gh(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> angular A-H...B term
!------------------------------------------------------------------------------
!> out of line term: rab
    tmp1 = -2.d0*aterm*ratio2*expo/(1+ratio2)**2/(rahprbh-rab)
    gi = -tmp1*rahprbh/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!> out of line term: rah,rbh
    gi = tmp1/rah
    dga(1:3) = gi*drah(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = tmp1/rbh
    dgb(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!------------------------------------------------------------------------------
!> angular A...LP-B term
!------------------------------------------------------------------------------
!> out of line term: rab
    tmp3 = -2.d0*lpterm*ratio2_lp*expo_lp/(1+ratio2_lp)**2/(ralpprblp-rab)
    gi = -tmp3*ralpprblp/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!> out of line term: ralp,rblp
    gi = tmp3/ralp
    dga(1:3) = gi*dralp(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = tmp3/(rblp+1.0d-12)
    dgb(1:3) = gi*drblp(1:3)
    gb(1:3) = gb(1:3)-dga(1:3)
    glp(1:3) = -dga(1:3)!-dgb(1:3)

!> neighbor part: LP
    unit_vec = 0
    do i = 1,3
      unit_vec(i) = -1
      gii(1:3,i) = -lp_dist*dble(nbb)*(unit_vec/vnorm+(vector*vector(i)/sum(vector**2)**(1.5d0)))
      unit_vec = 0
    end do
    gnb_lp = matmul(gii,glp)

!------------------------------------------------------------------------------
!> angular A...nb(B)-B term
!------------------------------------------------------------------------------
!> out of line term: rab
    mask_nb = .true.
    do i = 1,nbb
      mask_nb(i) = .false.
      tmp2(i) = 2.d0*nbterm*product(outl_nb(1:nbb),mask_nb(1:nbb))*ratio2_nb(i)*expo_nb(i)/&
               & (1+ratio2_nb(i))**2/(ranbprbnb(i)-rab)
      gi_nb(i) = -tmp2(i)*ranbprbnb(i)/rab2
      dg(1:3) = gi_nb(i)*drab(1:3)
      ga(1:3) = ga(1:3)+dg(1:3)
      gb(1:3) = gb(1:3)-dg(1:3)
      mask_nb = .true.
    end do

!> out of line term: ranb,rbnb
    do i = 1,nbb
      gi_nb(i) = tmp2(i)/ranb(i)
      dga(1:3) = gi_nb(i)*dranb(1:3,i)
      ga(1:3) = ga(1:3)+dga(1:3)
      gi_nb(i) = tmp2(i)/rbnb(i)
      dgb(1:3) = gi_nb(i)*drbnb(1:3,i)
      gb(1:3) = gb(1:3)+dgb(1:3)
      dgnb(1:3) = -dga(1:3)-dgb(1:3)
      gnb(1:3,i) = dgnb(1:3)
    end do

!------------------------------------------------------------------------------
    if (nbb .lt. 1) then
      gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
      gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
      gdr(1:3,H) = gdr(1:3,H)+gh(1:3)
      return
    end if

!------------------------------------------------------------------------------
!> move gradients into place
    gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
    gdr(1:3,B) = gdr(1:3,B)+gb(1:3)+gnb_lp(1:3)
    gdr(1:3,H) = gdr(1:3,H)+gh(1:3)
    do i = 1,nbb
      gdr(1:3,topo%nb(i,B)) = gdr(1:3,topo%nb(i,B))+gnb(1:3,i)-gnb_lp(1:3)/dble(nbb)
    end do

  end subroutine abhgfnff_eg2_rnr

!> subroutine for case 3: A-H...B, B is 0=C including two in plane LPs at B
!> this is the multiplicative version of incorporationg etors and ebend
!> equal to abhgfnff_eg2_new multiplied by etors and eangl
  subroutine abhgfnff_eg3(n,A,B,H,at,xyz,q,srab,energy,gdr,param,topo,gangl,gtors)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer A,B,H,n,at(n)
    real(wp) :: xyz(3,n),energy,gdr(3,n)
    real(wp) :: gangl(3,n),gtors(3,n)   !> work space (no values in or out)
    real(wp) :: q(2,n)   !> charge factors of H (1) and of A/B (2), see gfnff_hbq_update
    real(wp) :: srab(n*(n+1)/2)    ! dist

    real(wp) :: outl,dampl,damps,rdamp,damp
    real(wp) :: ddamp,rabdamp,rbhdamp
    real(wp) :: ratio1,ratio2,ratio2_nb(hbmxnb),ratio3
    real(wp) :: xm,ym,zm
    real(wp) :: rab,rah,rbh,rab2,rah2,rbh2,rah4,rbh4
    real(wp) :: ranb(hbmxnb),ranb2(hbmxnb),rbnb(hbmxnb),rbnb2(hbmxnb)
    real(wp) :: drah(3),drbh(3),drab(3),drm(3)
    real(wp) :: dranb(3,hbmxnb),drbnb(3,hbmxnb)
    real(wp) :: dg(3),dga(3),dgb(3),dgh(3),dgnb(3)
    real(wp) :: ga(3),gb(3),gh(3),gnb(3,hbmxnb)
    real(wp) :: phi,phi0,r0,t0,fc,tshift,bshift
    real(wp) :: eangl,etors
    real(wp) :: etmp(20),g3tmp(3,3),g4tmp(3,4,20)
    real(wp) :: ratio,qhoutl,radab
    real(wp) :: gi,gi_nb(hbmxnb)
    real(wp) :: tmp1,tmp2(hbmxnb)
    real(wp) :: rahprbh,ranbprbnb(hbmxnb)
    real(wp) :: ex1a,ex2a,ex1b,ex2b,ex1h,ex2h,expo,expo_nb(hbmxnb)
    real(wp) :: eabh
    real(wp) :: aterm,dterm,nbterm,bterm,tterm
    real(wp) :: qa,qb,qh
    real(wp) :: ca(2),cb(2)
    real(wp) :: gqa,gqb,gqh
    real(wp) :: shortcut
    real(wp) :: tlist(5,hbmxnb)
    real(wp) :: vtors(2,hbmxnb)
    real(wp) :: const
    real(wp) :: outl_nb(hbmxnb),outl_nb_tot
    logical mask_nb(hbmxnb),t_mask(20)

!> proportion between Rbh und Rab distance dependencies
    real(wp) :: p_bh
    real(wp) :: p_ab

    integer C,D
    integer i,j,ii,jj,kk,ll,ij,lina
    integer nbb,nbc
    integer ntors,rn

    lina(i,j) = min(i,j)+max(i,j)*(max(i,j)-1)/2

    p_bh = 1.d0+param%hbabmix
    p_ab = -param%hbabmix

    !> gdr is zero on entry (kept so by the caller); only A, H, C (the neighbour of B)
    !> and the neighbours of C, including B, are written. gtors and gangl are zeroed
    !> below for the same atoms, once C is known.
    energy = 0
    etors = 0
    eangl = 0

    call hbonds(A,B,ca,cb,param,topo)

!> Determine all neighbors for torsion term
!>   A
!>    \         tors:
!>     H        ll
!>      :        \
!>       O        jj
!>       ||       |
!>       C        kk
!>      / \       \
!>     R1  R2      ii
!------------------------------------------
    nbb = topo%nb(20,B)
    C = topo%nb(nbb,B)
    nbc = topo%nb(20,C)
    ntors = nbc-nbb
    if (ntors .gt. 0) then
      gtors(1:3,C) = 0.0_wp
      gtors(1:3,H) = 0.0_wp
      gangl(1:3,C) = 0.0_wp
      gangl(1:3,H) = 0.0_wp
      do i = 1,nbc
        gtors(1:3,topo%nb(i,C)) = 0.0_wp
        gangl(1:3,topo%nb(i,C)) = 0.0_wp
      end do
    else !> (the bend below then uses jj, kk, ll from no torsion, as before)
      gtors = 0
      gangl = 0
    end if

    nbb = topo%nb(20,B)
!> Neighbours of B
    do i = 1,nbb
!> compute distances
      dranb(1:3,i) = xyz(1:3,A)-xyz(1:3,topo%nb(i,B))
      drbnb(1:3,i) = xyz(1:3,B)-xyz(1:3,topo%nb(i,B))
!> A-nb(B) distance
      ranb2(i) = sum(dranb(1:3,i)**2)
      ranb(i) = sqrt(ranb2(i))
!> B-nb(B) distance
      rbnb2(i) = sum(drbnb(1:3,i)**2)
      rbnb(i) = sqrt(rbnb2(i))
    end do

!> distances A-B, A-H, B-H
    ij = lina(A,B)
    rab = srab(ij)
    ij = lina(A,H)
    rah = srab(ij)
    ij = lina(B,H)
    rbh = srab(ij)

    rahprbh = rah+rbh+1.d-12
    radab = param%rad(at(A))+param%rad(at(B))

!> out-of-line damp: A-H...B
    expo = (param%hbacut/radab)*(rahprbh/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow

!> the distance vectors and the squared distances (see srab in gfnff_eg), formed
!> after the return: many terms leave there
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)
    rab2 = ((drab(1)*drab(1))+(drab(2)*drab(2)))+(drab(3)*drab(3))
    drah(1:3) = xyz(1:3,A)-xyz(1:3,H)
    rah2 = ((drah(1)*drah(1))+(drah(2)*drah(2)))+(drah(3)*drah(3))
    drbh(1:3) = xyz(1:3,B)-xyz(1:3,H)
    rbh2 = ((drbh(1)*drbh(1))+(drbh(2)*drbh(2)))+(drbh(3)*drbh(3))

    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!> out-of-line damp: A...nb(B)-B
    do i = 1,nbb
      ranbprbnb(i) = ranb(i)+rbnb(i)+1.d-12
      expo_nb(i) = (param%hbnbcut/radab)*(ranbprbnb(i)/rab-1.d0)
      ratio2_nb(i) = exp(-expo_nb(i))
      outl_nb(i) = (2.d0/(1.d0+ratio2_nb(i)))-1.0d0
    end do
    outl_nb_tot = product(outl_nb(1:nbb))

!> long range damping
    ratio1 = hbpow(rab2/param%hblongcut,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!> short range damping
    shortcut = param%hbscut*radab
    ratio3 = (shortcut/rab2)**6
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    ddamp = (-2.d0*param%hbalp*ratio1/(1.d0+ratio1))+(2.d0*param%hbalp*ratio3/(1.d0+ratio3))
    rbhdamp = damp*((p_bh/rbh2/rbh))
    rabdamp = damp*((p_ab/rab2/rab))
    rdamp = rbhdamp+rabdamp

!> Set up torsion paramter
    j = 0
    do i = 1,nbc
      if (topo%nb(i,C) == B) cycle
      j = j+1
      tlist(1,j) = topo%nb(i,C)
      tlist(2,j) = B
      tlist(3,j) = C
      tlist(4,j) = H
      tlist(5,j) = 2
      t0 = 180
      phi0 = t0*pi/180.
      vtors(1,j) = phi0-(pi/2.0)
      vtors(2,j) = param%tors_hb
    end do

!> Calculate etors
    do i = 1,ntors
      ii = tlist(1,i)
      jj = tlist(2,i)
      kk = tlist(3,i)
      ll = tlist(4,i)
      rn = tlist(5,i)
      phi0 = vtors(1,i)
      tshift = vtors(2,i)
      call egtors_nci_mul(ii,jj,kk,ll,rn,phi0,tshift,n,at,xyz,etmp(i),g4tmp(:,:,i))
    end do
    etors = product(etmp(1:ntors))

!> Calculate gtors
    t_mask = .true.
    do i = 1,ntors
      t_mask(i) = .false.
      ii = tlist(1,i)
      jj = tlist(2,i)
      kk = tlist(3,i)
      ll = tlist(4,i)
      gtors(1:3,ii) = gtors(1:3,ii)+g4tmp(1:3,1,i)*product(etmp(1:ntors),t_mask(1:ntors))
      gtors(1:3,jj) = gtors(1:3,jj)+g4tmp(1:3,2,i)*product(etmp(1:ntors),t_mask(1:ntors))
      gtors(1:3,kk) = gtors(1:3,kk)+g4tmp(1:3,3,i)*product(etmp(1:ntors),t_mask(1:ntors))
      gtors(1:3,ll) = gtors(1:3,ll)+g4tmp(1:3,4,i)*product(etmp(1:ntors),t_mask(1:ntors))
      t_mask = .true.
    end do

!> Calculate eangl + gangl
    r0 = 120
    phi0 = r0*pi/180.
    bshift = param%bend_hb
    fc = 1.0d0-bshift
    call egbend_nci_mul(jj,kk,ll,phi0,fc,n,at,xyz,eangl,g3tmp)
    gangl(1:3,jj) = gangl(1:3,jj)+g3tmp(1:3,1)
    gangl(1:3,kk) = gangl(1:3,kk)+g3tmp(1:3,2)
    gangl(1:3,ll) = gangl(1:3,ll)+g3tmp(1:3,3)

!     charge scaled terms of H, A and B (tabulated per atom, see gfnff_hbq_update)
    qh = q(1,H)
    qa = q(2,A)
    qb = q(2,B)

    qhoutl = qh*outl*outl_nb_tot

!> constant values, no gradient
    const = ca(2)*qa*cb(1)*qb*param%xhaci_coh

!> energy
    energy = -rdamp*qhoutl*eangl*etors*const

!> gradient

    aterm = -rdamp*qh*outl_nb_tot*eangl*etors*const
    nbterm = -rdamp*qh*outl*eangl*etors*const
    dterm = -qhoutl*eangl*etors*const
    tterm = -rdamp*qhoutl*eangl*const
    bterm = -rdamp*qhoutl*etors*const

!------------------------------------------------------------------------------
!> damping part: rab
    gi = ((rabdamp+rbhdamp)*ddamp-3.d0*rabdamp)/rab2
    gi = gi*dterm
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = dg(1:3)
    gb(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> damping part: rbh
    gi = -3.d0*rbhdamp/rbh2
    gi = gi*dterm
    dg(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dg(1:3)
    gh(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> angular A-H...B term
!------------------------------------------------------------------------------
!> out of line term: rab
    tmp1 = -2.d0*aterm*ratio2*expo/(1+ratio2)**2/(rahprbh-rab)
    gi = -tmp1*rahprbh/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!> out of line term: rah,rbh
    gi = tmp1/rah
    dga(1:3) = gi*drah(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = tmp1/rbh
    dgb(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!------------------------------------------------------------------------------
!> angular A...nb(B)-B term
!------------------------------------------------------------------------------
!> out of line term: rab
    mask_nb = .true.
    do i = 1,nbb
      mask_nb(i) = .false.
      tmp2(i) = 2.d0*nbterm*product(outl_nb(1:nbb),mask_nb(1:nbb))*ratio2_nb(i)*expo_nb(i)/&
               & (1+ratio2_nb(i))**2/(ranbprbnb(i)-rab)
      gi_nb(i) = -tmp2(i)*ranbprbnb(i)/rab2
      dg(1:3) = gi_nb(i)*drab(1:3)
      ga(1:3) = ga(1:3)+dg(1:3)
      gb(1:3) = gb(1:3)-dg(1:3)
      mask_nb = .true.
    end do

!> out of line term: ranb,rbnb
    do i = 1,nbb
      gi_nb(i) = tmp2(i)/ranb(i)
      dga(1:3) = gi_nb(i)*dranb(1:3,i)
      ga(1:3) = ga(1:3)+dga(1:3)
      gi_nb(i) = tmp2(i)/rbnb(i)
      dgb(1:3) = gi_nb(i)*drbnb(1:3,i)
      gb(1:3) = gb(1:3)+dgb(1:3)
      dgnb(1:3) = -dga(1:3)-dgb(1:3)
      gnb(1:3,i) = dgnb(1:3)
    end do

!------------------------------------------------------------------------------
    if (nbb .lt. 1) then
      gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
      gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
      gdr(1:3,H) = gdr(1:3,H)+gh(1:3)
      return
    end if

!------------------------------------------------------------------------------
!> torsion term H...B=C<R1,R2
!------------------------------------------------------------------------------
    do i = 1,ntors
      ii = tlist(1,i)
      gdr(1:3,ii) = gdr(1:3,ii)+gtors(1:3,ii)*tterm
    end do
    gdr(1:3,jj) = gdr(1:3,jj)+gtors(1:3,jj)*tterm
    gdr(1:3,kk) = gdr(1:3,kk)+gtors(1:3,kk)*tterm
    gdr(1:3,ll) = gdr(1:3,ll)+gtors(1:3,ll)*tterm

!------------------------------------------------------------------------------
!> angle term H...B=C
!------------------------------------------------------------------------------
    gdr(1:3,jj) = gdr(1:3,jj)+gangl(1:3,jj)*bterm
    gdr(1:3,kk) = gdr(1:3,kk)+gangl(1:3,kk)*bterm
    gdr(1:3,ll) = gdr(1:3,ll)+gangl(1:3,ll)*bterm

!------------------------------------------------------------------------------
!> move gradients into place
    gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
    gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
    gdr(1:3,H) = gdr(1:3,H)+gh(1:3)
    do i = 1,nbb
      gdr(1:3,topo%nb(i,B)) = gdr(1:3,topo%nb(i,B))+gnb(1:3,i)
    end do

  end subroutine abhgfnff_eg3

!> subroutine for case 3: A-H...B, B is 0=C including two in plane LPs at B
!> this is the multiplicative version of incorporationg etors and ebend without neighbor LP
  subroutine abhgfnff_eg3_mul(n,A,B,H,at,xyz,q,srab,energy,gdr,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer A,B,H,C,D,n,at(n)
    real(wp) :: xyz(3,n),energy,gdr(3,n)
    real(wp) :: q(2,n)   !> charge factors of H (1) and of A/B (2), see gfnff_hbq_update
    real(wp) :: srab(n*(n+1)/2)    ! dist

    real(wp) :: outl,dampl,damps,rdamp,damp
    real(wp) :: ddamp,rabdamp,rbhdamp
    real(wp) :: ratio1,ratio2,ratio2_nb(topo%nb(20,B)),ratio3
    real(wp) :: xm,ym,zm
    real(wp) :: rab,rah,rbh,rab2,rah2,rbh2,rah4,rbh4
    real(wp) :: ranb(topo%nb(20,B)),ranb2(topo%nb(20,B)),rbnb(topo%nb(20,B)),rbnb2(topo%nb(20,B))
    real(wp) :: drah(3),drbh(3),drab(3),drm(3)
    real(wp) :: dranb(3,topo%nb(20,B)),drbnb(3,topo%nb(20,B))
    real(wp) :: dg(3),dga(3),dgb(3),dgh(3),dgnb(3)
    real(wp) :: ga(3),gb(3),gh(3),gnb(3,topo%nb(20,B))
    real(wp) :: phi,phi0,r0,fc,tshift,bshift
    real(wp) :: eangl,etors,gangl(3,n),gtors(3,n)
    real(wp) :: etmp,g3tmp(3,3),g4tmp(3,4)
    real(wp) :: denom,ratio,qhoutl,radab
    real(wp) :: gi,gi_nb(topo%nb(20,B))
    real(wp) :: tmp1,tmp2(topo%nb(20,B))
    real(wp) :: rahprbh,ranbprbnb(topo%nb(20,B))
    real(wp) :: ex1a,ex2a,ex1b,ex2b,ex1h,ex2h,expo,expo_nb(topo%nb(20,B))
    real(wp) :: eabh
    real(wp) :: aterm,dterm,bterm,tterm
    real(wp) :: qa,qb,qh
    real(wp) :: ca(2),cb(2)
    real(wp) :: gqa,gqb,gqh
    real(wp) :: shortcut
    real(wp) :: const
    real(wp) :: tlist(5,topo%nb(20,topo%nb(1,B)))
    real(wp) :: vtors(2,topo%nb(20,topo%nb(1,B)))
    logical mask_nb(topo%nb(20,B))

!> proportion between Rbh und Rab distance dependencies
    real(wp) :: p_bh
    real(wp) :: p_ab

    integer i,j,ii,jj,kk,ll,ij,lina
    integer nbb,nbc
    integer ntors,rn

    lina(i,j) = min(i,j)+max(i,j)*(max(i,j)-1)/2

    p_bh = 1.d0+param%hbabmix
    p_ab = -param%hbabmix

    gdr = 0
    energy = 0
    etors = 0
    gtors = 0
    eangl = 0
    gangl = 0

    call hbonds(A,B,ca,cb,param,topo)

!> Determine all neighbors for torsion term
!>   A
!>    \         tors:
!>     H        ll
!>      :        \
!>       O        jj
!>       ||       |
!>       C        kk
!>      / \       \
!>     R1  R2      ii
!------------------------------------------
    nbb = topo%nb(20,B)
    C = topo%nb(nbb,B)
    nbc = topo%nb(20,C)
    ntors = nbc-nbb

!> distances A-B, A-H, B-H
    ij = lina(A,B)
    rab = srab(ij)
    ij = lina(A,H)
    rah = srab(ij)
    ij = lina(B,H)
    rbh = srab(ij)

    rahprbh = rah+rbh+1.d-12
    radab = param%rad(at(A))+param%rad(at(B))

!> out-of-line damp: A-H...B
    expo = (param%hbacut/radab)*(rahprbh/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow

!> the distance vectors and the squared distances (see srab in gfnff_eg), formed
!> after the return: many terms leave there
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)
    rab2 = ((drab(1)*drab(1))+(drab(2)*drab(2)))+(drab(3)*drab(3))
    drah(1:3) = xyz(1:3,A)-xyz(1:3,H)
    rah2 = ((drah(1)*drah(1))+(drah(2)*drah(2)))+(drah(3)*drah(3))
    drbh(1:3) = xyz(1:3,B)-xyz(1:3,H)
    rbh2 = ((drbh(1)*drbh(1))+(drbh(2)*drbh(2)))+(drbh(3)*drbh(3))

    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!> long range damping
    ratio1 = hbpow(rab2/param%hblongcut,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!> short range damping
    shortcut = param%hbscut*radab
    ratio3 = hbpow(shortcut/rab2,param%hbalp)
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    ddamp = (-2.d0*param%hbalp*ratio1/(1.d0+ratio1))+(2.d0*param%hbalp*ratio3/(1.d0+ratio3))
    rbhdamp = damp*((p_bh/rbh2/rbh))
    rabdamp = damp*((p_ab/rab2/rab))
    rdamp = rbhdamp+rabdamp

!> Set up torsion paramter
    j = 0
    do i = 1,nbc
      if (topo%nb(i,C) == B) cycle
      j = j+1
      tlist(1,j) = topo%nb(i,C)
      tlist(2,j) = B
      tlist(3,j) = C
      tlist(4,j) = H
      tlist(5,j) = 2
      vtors(1,j) = pi/2.0
      vtors(2,j) = 0.70
    end do

!> Calculate etors
    do i = 1,ntors
      ii = tlist(1,i)
      jj = tlist(2,i)
      kk = tlist(3,i)
      ll = tlist(4,i)
      rn = tlist(5,i)
      phi0 = vtors(1,i)
      tshift = vtors(2,i)
      phi = valijklff(n,xyz,ii,jj,kk,ll)
      call egtors_nci_mul(ii,jj,kk,ll,rn,phi0,tshift,n,at,xyz,etmp,g4tmp)
      gtors(1:3,ii) = gtors(1:3,ii)+g4tmp(1:3,1)
      gtors(1:3,jj) = gtors(1:3,jj)+g4tmp(1:3,2)
      gtors(1:3,kk) = gtors(1:3,kk)+g4tmp(1:3,3)
      gtors(1:3,ll) = gtors(1:3,ll)+g4tmp(1:3,4)
      etors = etors+etmp
    end do
    etors = etors/ntors

    r0 = 120
    phi0 = r0*pi/180.
    bshift = 0.1
    fc = 1.0d0-bshift
    call bangl(xyz,kk,jj,ll,phi)
    call egbend_nci_mul(jj,kk,ll,phi0,fc,n,at,xyz,etmp,g3tmp)
    gangl(1:3,jj) = gangl(1:3,jj)+g3tmp(1:3,1)
    gangl(1:3,kk) = gangl(1:3,kk)+g3tmp(1:3,2)
    gangl(1:3,ll) = gangl(1:3,ll)+g3tmp(1:3,3)
    eangl = eangl+etmp

!     charge scaled terms of H, A and B (tabulated per atom, see gfnff_hbq_update)
    qh = q(1,H)
    qa = q(2,A)
    qb = q(2,B)

!> max distance to neighbors excluded, would lead to linear C=O-H
    qhoutl = qh*outl

!> constant values, no gradient
    const = ca(2)*qa*cb(1)*qb*param%xhaci_globabh

!> energy
    energy = -rdamp*qhoutl*const*eangl*etors

!> gradient

    aterm = -rdamp*qh*etors*eangl*const
    dterm = -qhoutl*etors*eangl*const
    tterm = -rdamp*qhoutl*eangl*const/ntors
    bterm = -rdamp*qhoutl*etors*const

!------------------------------------------------------------------------------
!> damping part: rab
    gi = ((rabdamp+rbhdamp)*ddamp-3.d0*rabdamp)/rab2
    gi = gi*dterm
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = dg(1:3)
    gb(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!>  damping part: rbh
    gi = -3.d0*rbhdamp/rbh2
    gi = gi*dterm
    dg(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dg(1:3)
    gh(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> angular A-H...B term
!------------------------------------------------------------------------------
!> out of line term: rab
    tmp1 = -2.d0*aterm*ratio2*expo/(1+ratio2)**2/(rahprbh-rab)
    gi = -tmp1*rahprbh/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!> out of line term: rah,rbh
    gi = tmp1/rah
    dga(1:3) = gi*drah(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = tmp1/rbh
    dgb(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!------------------------------------------------------------------------------
!> torsion term H...B=C<R1,R2
!------------------------------------------------------------------------------
    do i = 1,ntors
      ii = tlist(1,i)
      gdr(1:3,ii) = gdr(1:3,ii)+gtors(1:3,ii)*tterm
    end do
    gdr(1:3,jj) = gdr(1:3,jj)+gtors(1:3,jj)*tterm
    gdr(1:3,kk) = gdr(1:3,kk)+gtors(1:3,kk)*tterm
    gdr(1:3,ll) = gdr(1:3,ll)+gtors(1:3,ll)*tterm

!------------------------------------------------------------------------------
!> angle term H...B=C
!------------------------------------------------------------------------------
    gdr(1:3,jj) = gdr(1:3,jj)+gangl(1:3,jj)*bterm
    gdr(1:3,kk) = gdr(1:3,kk)+gangl(1:3,kk)*bterm
    gdr(1:3,ll) = gdr(1:3,ll)+gangl(1:3,ll)*bterm

!------------------------------------------------------------------------------
!> move gradients into place
    gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
    gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
    gdr(1:3,H) = gdr(1:3,H)+gh(1:3)

  end subroutine abhgfnff_eg3_mul

!> subroutine for case 3: A-H...B, B is 0=C including two in plane LPs at B
!> this is the additive version of incorporationg etors and ebend
!> This subroutine is currently unused
  subroutine abhgfnff_eg3_add(n,A,B,H,at,xyz,q,srab,energy,gdr,param,topo)
    implicit none
    type(TGFFData),intent(in) :: param
    type(TGFFTopology),intent(in) :: topo
    integer A,B,H,C,D,n,at(n)
    real(wp) :: xyz(3,n),energy,gdr(3,n)
    real(wp) :: q(2,n)   !> charge factors of H (1) and of A/B (2), see gfnff_hbq_update
    real(wp) :: srab(n*(n+1)/2)    ! dist

    real(wp) :: outl,dampl,damps,rdamp,damp
    real(wp) :: ddamp,rabdamp,rbhdamp
    real(wp) :: ratio1,ratio2,ratio2_nb(topo%nb(20,B)),ratio3
    real(wp) :: xm,ym,zm
    real(wp) :: rab,rah,rbh,rab2,rah2,rbh2,rah4,rbh4
    real(wp) :: ranb(topo%nb(20,B)),ranb2(topo%nb(20,B)),rbnb(topo%nb(20,B)),rbnb2(topo%nb(20,B))
    real(wp) :: drah(3),drbh(3),drab(3),drm(3)
    real(wp) :: dranb(3,topo%nb(20,B)),drbnb(3,topo%nb(20,B))
    real(wp) :: dg(3),dga(3),dgb(3),dgh(3),dgnb(3)
    real(wp) :: ga(3),gb(3),gh(3),gnb(3,topo%nb(20,B))
    real(wp) :: phi,phi0,r0,fc
    real(wp) :: eangl,etors
    real(wp) :: etmp,g3tmp(3,3),g4tmp(3,4)
    real(wp) :: denom,ratio,qhoutl,radab
    real(wp) :: gi,gi_nb(topo%nb(20,B))
    real(wp) :: tmp1,tmp2(topo%nb(20,B))
    real(wp) :: rahprbh,ranbprbnb(topo%nb(20,B))
    real(wp) :: ex1a,ex2a,ex1b,ex2b,ex1h,ex2h,expo,expo_nb(topo%nb(20,B))
    real(wp) :: eabh
    real(wp) :: aterm,dterm,nbterm
    real(wp) :: qa,qb,qh
    real(wp) :: ca(2),cb(2)
    real(wp) :: gqa,gqb,gqh
    real(wp) :: shortcut
    real(wp) :: const
    real(wp) :: outl_nb(topo%nb(20,B)),outl_nb_tot
    real(wp) :: tlist(5,topo%nb(20,topo%nb(1,B)))
    real(wp) :: vtors(2,topo%nb(20,topo%nb(1,B)))
    logical mask_nb(topo%nb(20,B))

!> proportion between Rbh und Rab distance dependencies
    real(wp) :: p_bh
    real(wp) :: p_ab

    integer i,j,ii,jj,kk,ll,ij,lina
    integer nbb,nbc
    integer ntors,rn

    lina(i,j) = min(i,j)+max(i,j)*(max(i,j)-1)/2

    p_bh = 1.d0+param%hbabmix
    p_ab = -param%hbabmix

    gdr = 0
    energy = 0
    etors = 0
    eangl = 0

    call hbonds(A,B,ca,cb,param,topo)

!> Determine all neighbors for torsion term
!>   A
!>    \         tors:
!>     H        ll
!>      :        \
!>       O        jj
!>       ||       |
!>       C        kk
!>      / \       \
!>     R1  R2      ii
!------------------------------------------
    nbb = topo%nb(20,B)
    C = topo%nb(nbb,B)
    nbc = topo%nb(20,C)
    ntors = nbc-nbb

!> distances A-B, A-H, B-H
    ij = lina(A,B)
    rab = srab(ij)
    ij = lina(A,H)
    rah = srab(ij)
    ij = lina(B,H)
    rbh = srab(ij)

    rahprbh = rah+rbh+1.d-12
    radab = param%rad(at(A))+param%rad(at(B))

!> out-of-line damp: A-H...B
    expo = (param%hbacut/radab)*(rahprbh/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow

!> the distance vectors and the squared distances (see srab in gfnff_eg), formed
!> after the return: many terms leave there
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)
    rab2 = ((drab(1)*drab(1))+(drab(2)*drab(2)))+(drab(3)*drab(3))
    drah(1:3) = xyz(1:3,A)-xyz(1:3,H)
    rah2 = ((drah(1)*drah(1))+(drah(2)*drah(2)))+(drah(3)*drah(3))
    drbh(1:3) = xyz(1:3,B)-xyz(1:3,H)
    rbh2 = ((drbh(1)*drbh(1))+(drbh(2)*drbh(2)))+(drbh(3)*drbh(3))

    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!> long range damping
    ratio1 = hbpow(rab2/param%hblongcut,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!> short range damping
    shortcut = param%hbscut*radab
    ratio3 = hbpow(shortcut/rab2,param%hbalp)
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    ddamp = (-2.d0*param%hbalp*ratio1/(1.d0+ratio1))+(2.d0*param%hbalp*ratio3/(1.d0+ratio3))
    rbhdamp = damp*((p_bh/rbh2/rbh))
    rabdamp = damp*((p_ab/rab2/rab))
    rdamp = rbhdamp+rabdamp

!> Set up torsion paramter
    j = 0
    do i = 1,nbc
      if (topo%nb(i,C) == B) cycle
      j = j+1
      tlist(1,j) = topo%nb(i,C)
      tlist(2,j) = B
      tlist(3,j) = C
      tlist(4,j) = H
      tlist(5,j) = 2
      vtors(1,j) = pi
      vtors(2,j) = 0.30
    end do

!> Calculate etors
    do i = 1,ntors
      ii = tlist(1,i)
      jj = tlist(2,i)
      kk = tlist(3,i)
      ll = tlist(4,i)
      rn = tlist(5,i)
      phi0 = vtors(1,i)
      fc = vtors(2,i)
      phi = valijklff(n,xyz,ii,jj,kk,ll)
      call egtors_nci(ii,jj,kk,ll,rn,phi0,fc,n,at,xyz,etmp,g4tmp,param)
      gdr(1:3,ii) = gdr(1:3,ii)+g4tmp(1:3,1)
      gdr(1:3,jj) = gdr(1:3,jj)+g4tmp(1:3,2)
      gdr(1:3,kk) = gdr(1:3,kk)+g4tmp(1:3,3)
      gdr(1:3,ll) = gdr(1:3,ll)+g4tmp(1:3,4)
      etors = etors+etmp
    end do

!> Calculate eangl + gangl
    write (stdout,*) 'angle atoms          phi0   phi      FC'
    r0 = 120
    phi0 = r0*pi/180.
    fc = 0.20
    call bangl(xyz,kk,jj,ll,phi)
    write (stdout,'(3i5,2x,3f8.3)') &
    &   jj,kk,ll,phi0*180./pi,phi*180./pi,fc
    call egbend_nci(jj,kk,ll,phi0,fc,n,at,xyz,etmp,g3tmp,param)
    gdr(1:3,jj) = gdr(1:3,jj)+g3tmp(1:3,1)
    gdr(1:3,kk) = gdr(1:3,kk)+g3tmp(1:3,2)
    gdr(1:3,ll) = gdr(1:3,ll)+g3tmp(1:3,3)
    eangl = eangl+etmp

!     charge scaled terms of H, A and B (tabulated per atom, see gfnff_hbq_update)
    qh = q(1,H)
    qa = q(2,A)
    qb = q(2,B)

!> max distance to neighbors excluded, would lead to linear C=O-H
    qhoutl = qh*outl

!> constant values, no gradient
    const = ca(2)*qa*cb(1)*qb*param%xhaci_globabh

!> energy
    energy = -rdamp*qhoutl*const+etors+eangl

!> gradient

    aterm = -rdamp*qh*const
    dterm = -qhoutl*const

!------------------------------------------------------------------------------
!> damping part: rab
    gi = ((rabdamp+rbhdamp)*ddamp-3.d0*rabdamp)/rab2
    gi = gi*dterm
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = dg(1:3)
    gb(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> damping part: rbh
    gi = -3.d0*rbhdamp/rbh2
    gi = gi*dterm
    dg(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dg(1:3)
    gh(1:3) = -dg(1:3)

!------------------------------------------------------------------------------
!> angular A-H...B term
!------------------------------------------------------------------------------
!> out of line term: rab
    tmp1 = -2.d0*aterm*ratio2*expo/(1+ratio2)**2/(rahprbh-rab)
    gi = -tmp1*rahprbh/rab2
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = ga(1:3)+dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!> out of line term: rah,rbh
    gi = tmp1/rah
    dga(1:3) = gi*drah(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = tmp1/rbh
    dgb(1:3) = gi*drbh(1:3)
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgh(1:3) = -dga(1:3)-dgb(1:3)
    gh(1:3) = gh(1:3)+dgh(1:3)

!------------------------------------------------------------------------------
!> move gradients into place
    gdr(1:3,A) = gdr(1:3,A)+ga(1:3)
    gdr(1:3,B) = gdr(1:3,B)+gb(1:3)
    gdr(1:3,H) = gdr(1:3,H)+gh(1:3)

  end subroutine abhgfnff_eg3_add

!ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
! XB energy and analytical gradient
!ccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc

  subroutine rbxgfnff_eg(n,A,B,X,at,xyz,q,energy,gdr,param)
    implicit none
    type(TGFFData),intent(in) :: param
    integer               :: A,B,X,n,at(n)
    real(wp)                :: xyz(3,n)
    real(wp),intent(inout)  :: energy,gdr(3,3)
    real(wp)                :: q(n)

    real(wp) :: outl,dampl,damps,rdamp,damp
    real(wp) :: ratio1,ratio2,ratio3
    real(wp) :: rab,rax,rbx,rab2,rax2,rbx2,rax4,rbx4
    real(wp) :: drax(3),drbx(3),drab(3),drm(3)
    real(wp) :: dg(3),dga(3),dgb(3),dgx(3)
    real(wp) :: gi,ga(3),gb(3),gx(3)
    real(wp) :: ex1_a,ex2_a,ex1_b,ex2_b,ex1_x,ex2_x,expo
    real(wp) :: aterm,dterm
    real(wp) :: qa,qb,qx
    real(wp) :: cx,cb
    real(wp) :: gqa,gqb,gqx
    real(wp) :: shortcut,const

    integer i,j

    gdr = 0
    energy = 0

    cb = 1.!param%xhbas(at(B))
    cx = param%xbaci(at(X))

!> compute distances
    drax(1:3) = xyz(1:3,A)-xyz(1:3,X)
    drbx(1:3) = xyz(1:3,B)-xyz(1:3,X)
    drab(1:3) = xyz(1:3,A)-xyz(1:3,B)

!> A-B distance
    rab2 = sum(drab**2)
    rab = sqrt(rab2)

!> A-X distance
    rax2 = sum(drax**2)
    rax = sqrt(rax2)+1.d-12

!> B-X distance
    rbx2 = sum(drbx**2)
    rbx = sqrt(rbx2)+1.d-12

!> out-of-line damp
    expo = param%xbacut*((rax+rbx)/rab-1.d0)
    if (expo .gt. 15.0d0) return ! avoid overflow
    ratio2 = exp(expo)
    outl = 2.d0/(1.d0+ratio2)

!> long damping
    ratio1 = hbpow(rbx2/param%hblongcut_xb,param%hbalp)
    dampl = 1.d0/(1.d0+ratio1)

!> short damping
    shortcut = param%xbscut*(param%rad(at(A))+param%rad(at(B)))
    ratio3 = hbpow(shortcut/rbx2,param%hbalp)
    damps = 1.d0/(1.d0+ratio3)

    damp = damps*dampl
    rdamp = damp/rbx2/rbx ! **2

!> halogen charge scaled term
    ex1_x = exp(param%xbst*q(X))
    ex2_x = ex1_x+param%xbsf
    qx = ex1_x/ex2_x

!> donor charge scaled term
    ex1_b = exp(-param%xbst*q(B))
    ex2_b = ex1_b+param%xbsf
    qb = ex1_b/ex2_b

!> constant values, no gradient
    const = cb*qb*cx*qx

!> r^3 only sligxtly better than r^4
    aterm = -rdamp*const
    dterm = -outl*const
    energy = -rdamp*outl*const

!> damping part rab
    gi = rdamp*(-(2.d0*param%hbalp*ratio1/(1.d0+ratio1))+(2.d0*param%hbalp*ratio3&
   &     /(1.d0+ratio3))-3.d0)/rbx2   ! 4,5,6 instead of 3.
    gi = gi*dterm
    dg(1:3) = gi*drbx(1:3)
    gb(1:3) = dg(1:3)
    gx(1:3) = -dg(1:3)

!> out of line term: rab
    gi = 2.d0*ratio2*expo*(rax+rbx)/(1.d0+ratio2)**2/(rax+rbx-rab)/rab2
    gi = gi*aterm
    dg(1:3) = gi*drab(1:3)
    ga(1:3) = +dg(1:3)
    gb(1:3) = gb(1:3)-dg(1:3)

!> out of line term: rax,rbx
    gi = -2.d0*ratio2*expo/(1.d0+ratio2)**2/(rax+rbx-rab)/rax
    gi = gi*aterm
    dga(1:3) = gi*drax(1:3)
    ga(1:3) = ga(1:3)+dga(1:3)
    gi = -2.d0*ratio2*expo/(1.d0+ratio2)**2/(rax+rbx-rab)/rbx
    gi = gi*aterm
    dgb(1:3) = gi*drbx(1:3)
    gb(1:3) = gb(1:3)+dgb(1:3)
    dgx(1:3) = -dga(1:3)-dgb(1:3)
    gx(1:3) = gx(1:3)+dgx(1:3)

!> move gradients into place
    gdr(1:3,1) = ga(1:3)
    gdr(1:3,2) = gb(1:3)
    gdr(1:3,3) = gx(1:3)

    return
  end subroutine rbxgfnff_eg

!========================================================================================!
!> torsion term for rotation around triple bonded carbon
subroutine sTors_eg(m, n, xyz, topo, energy, dg)
   integer, intent(in) :: m
   integer, intent(in) :: n
   real(wp), intent(in) :: xyz(3,n)
   type(TGFFTopology), intent(in) :: topo
   real(wp), intent(out) :: energy
   real(wp), intent(out) :: dg(3,n)
   integer :: c1,c2,c3,c4
   integer :: i

   !> torsion angle between C1-C4
   real(wp) :: phi
   real(wp) :: erefhalf
   real(wp) :: dp1(3),dp2(3),dp3(3),dp4(3)

   energy = 0.0_wp
   dg(:,:) = 0.0_wp

   if ( .not. any(topo%sTorsl(:,m) .eq. 0)) then

      c1 = topo%sTorsl(1,m)
      c2 = topo%sTorsl(2,m)
      c3 = topo%sTorsl(5,m)
      c4 = topo%sTorsl(6,m)

      ! dihedral angle in radians!
      phi=valijklff(n,xyz,c1,c2,c3,c4)
      call dphidr(n,xyz,c1,c2,c3,c4,phi,dp1,dp2,dp3,dp4)

      ! reference energy for torsion of 90° !
      ! calculated with DLPNO-CCSD(T) CBS on diphenylacetylene !
      erefhalf = 3.75_wp*1.0e-4_wp  ! approx 1.97 kJ/mol !
      energy = -erefhalf*cos(2.0_wp*phi) + erefhalf
      do i=1, 3
         dg(i, c1) = dg(i, c1) + erefhalf*2.0_wp*sin(2.0_wp*phi)*dp1(i)
         dg(i, c2) = dg(i, c2) + erefhalf*2.0_wp*sin(2.0_wp*phi)*dp2(i)
         dg(i, c3) = dg(i, c3) + erefhalf*2.0_wp*sin(2.0_wp*phi)*dp3(i)
         dg(i, c4) = dg(i, c4) + erefhalf*2.0_wp*sin(2.0_wp*phi)*dp4(i)
      enddo
   endif

end subroutine sTors_eg



!========================================================================================!
end module gfnff_engrad_module
