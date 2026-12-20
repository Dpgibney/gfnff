! This file is part of gfnff.
!
! gfnff is free software: you can redistribute it and/or modify it under
! the terms of the GNU Lesser General Public License as published by
! the Free Software Foundation, either version 3 of the License, or
! (at your option) any later version.
!
! gfnff is distributed in the hope that it will be useful,
! but WITHOUT ANY WARRANTY; without even the implied warranty of
! MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
! GNU Lesser General Public License for more details.
!
! You should have received a copy of the GNU Lesser General Public License
! along with gfnff. If not, see <https://www.gnu.org/licenses/>.

!> Interfaces of the C code of the pair loops of the energy and gradient: math
!> functions on arrays (gfnff_vexp.c, gfnff_verf.c) and the row kernels
!> (gfnff_kernels.c: the terms of one atom with its partners, compiled for several
!> instruction sets with the same arithmetic per element; see there).
module gfnff_vecmath
  use iso_c_binding,only:c_int,c_double,c_float
  implicit none
  private
  public :: gfnff_vexp,gfnff_vexp_kind
  public :: gfnff_verf,gfnff_verf_kind
  public :: gfnff_kernel_level
  public :: gfnff_k_dist_row,gfnff_k_rep_dense,gfnff_k_rep_list
  public :: gfnff_k_hb_lists
  public :: gfnff_k_es_row,gfnff_k_eeq_row,gfnff_k_d3_row,gfnff_k_d3_dense
  public :: gfnff_k_c6_row,gfnff_k_cn_grad_row,gfnff_k_batm
  public :: gfnff_k_bend,gfnff_k_tors,gfnff_k_bonded,gfnff_k_bonded_block
  public :: gfnff_k_hb1,gfnff_k_hb2,gfnff_k_hb2_ld,gfnff_k_hbterms
  public :: gfnff_k_numsa,gfnff_k_solv
  public :: gfnff_k_gbnn,gfnff_k_gbpsi,gfnff_k_gbmat,gfnff_k_gbgrad,gfnff_k_gbhb
  public :: gfnff_k_gbcompact,gfnff_k_gbpsi_c,gfnff_k_dsdr,gfnff_k_brgemv,gfnff_k_gbexpand
  public :: gfnff_k_gbhb_c

  interface
    !> x(i) = exp(x(i)) for i = 1..n, with the values of the scalar exp. Where the
    !> processor and the math library allow it (checked once at run time against exp
    !> itself) four elements are computed at a time, else one after the other.
    subroutine gfnff_vexp(n,x) bind(C,name="gfnff_vexp")
      import :: c_int,c_double
      integer(c_int),value :: n
      real(c_double),intent(inout) :: x(*)
    end subroutine gfnff_vexp

    !> Which code gfnff_vexp uses: 1 = loop over exp, 2 = four at a time (AVX2/FMA).
    function gfnff_vexp_kind() bind(C,name="gfnff_vexp_kind") result(kind)
      import :: c_int
      integer(c_int) :: kind
    end function gfnff_vexp_kind

    !> x(i) = erf(x(i)) for i = 1..n, with the values of the scalar erf, in the same
    !> way (gfnff_verf.c). Elements beyond +-5.93, where erf is +-1 in double
    !> precision, cost next to nothing.
    subroutine gfnff_verf(n,x) bind(C,name="gfnff_verf")
      import :: c_int,c_double
      integer(c_int),value :: n
      real(c_double),intent(inout) :: x(*)
    end subroutine gfnff_verf

    !> Which code gfnff_verf uses: 1 = loop over erf, 2 = four at a time (AVX2/FMA).
    function gfnff_verf_kind() bind(C,name="gfnff_verf_kind") result(kind)
      import :: c_int
      integer(c_int) :: kind
    end function gfnff_verf_kind

    !> Which version of the row kernels is in use: 0 = x86-64 baseline (or any other
    !> machine), 1 = AVX2, 2 = AVX-512.
    function gfnff_kernel_level() bind(C,name="gfnff_kernel_level") result(level)
      import :: c_int
      integer(c_int) :: level
    end function gfnff_kernel_level

    !> r(j) = sqrt(r2) with r2 = (xi-x(j))**2+(yi-y(j))**2+(zi-z(j))**2 for j = 1..m.
    !> The result is the number of j with r2 < thr, nle the number of j with
    !> r2 <= thr2. (r2 is not stored: see sqdist in gfnff_kernels.c.)
    function gfnff_k_dist_row(m,xi,yi,zi,x,y,z,thr,thr2,r,nle) bind(C,name="gfnff_k_dist_row") result(nin)
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi,thr,thr2
      real(c_double),intent(in) :: x(*),y(*),z(*)
      real(c_double),intent(inout) :: r(*)
      integer(c_int),intent(out) :: nle
      integer(c_int) :: nin
    end function gfnff_k_dist_row

    !> The lists of hydrogen bonds of gfnff_hbset0 and gfnff_hbset: for the nab pairs
    !> ab(1:2,p) with a squared distance <= thr1 and the nh hydrogens h, the entries
    !> (A,B,H) of list 1 (hydrogen not bonded to A or B, or A and B bonded to each
    !> other, and the three squared distances together < thr2) and of list 2 (hydrogen
    !> bonded to A: (A,B,H), or to B: (B,A,H), and A, B not bonded). n1, n2 are the
    !> numbers of entries; they are written to l1, l2 only if fill /= 0. xyz(3,n),
    !> bpair the packed triangle of the bond distances (1 = bonded).
    subroutine gfnff_k_hb_lists(n,nab,ab,nh,h,xyz,bpair,thr1,thr2,fill,l1,l2,n1,n2) &
       &       bind(C,name="gfnff_k_hb_lists")
      import :: c_int,c_double
      integer(c_int),value :: n,nab,nh,fill
      integer(c_int),intent(in) :: ab(*),h(*),bpair(*)
      real(c_double),intent(in) :: xyz(*)
      real(c_double),value :: thr1,thr2
      integer(c_int),intent(inout) :: l1(*),l2(*)
      integer(c_int),intent(out) :: n1,n2
    end subroutine gfnff_k_hb_lists

    !> Non-bonded repulsion of atom i with its partners j = 1..m as they are stored:
    !> energies e and r3 = dE/dr_i per partner (zero for the partners beyond the
    !> cutoff or bonded to i), r3 added to gsx, gsy, gsz of the partners. The
    !> energies are added to erep and gacc = -sum(r3) is returned (the gradient of
    !> atom i), both in the order of the partners.
    subroutine gfnff_k_rep_dense(m,xi,yi,zi,zi_rep,repscal,xj,yj,zj,rab,alp,zj_rep,bp,thr, &
       &                         ex,e,r3x,r3y,r3z,gsx,gsy,gsz,erep,gacc) bind(C,name="gfnff_k_rep_dense")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi,zi_rep,repscal,thr
      real(c_double),intent(in) :: xj(*),yj(*),zj(*),rab(*),alp(*),zj_rep(*)
      integer(c_int),intent(in) :: bp(*)
      real(c_double),intent(inout) :: ex(*),e(*),r3x(*),r3y(*),r3z(*),gsx(*),gsy(*),gsz(*)
      real(c_double),intent(inout) :: erep
      real(c_double),intent(out) :: gacc(3)
    end subroutine gfnff_k_rep_dense

    !> The same for m partners that were collected: e and r3 only.
    subroutine gfnff_k_rep_list(m,xi,yi,zi,zi_rep,repscal,xj,yj,zj,rab,alp,zj_rep, &
       &                        ex,e,r3x,r3y,r3z) bind(C,name="gfnff_k_rep_list")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi,zi_rep,repscal
      real(c_double),intent(in) :: xj(*),yj(*),zj(*),rab(*),alp(*),zj_rep(*)
      real(c_double),intent(inout) :: ex(*),e(*),r3x(*),r3y(*),r3z(*)
    end subroutine gfnff_k_rep_list

    !> EEQ pair terms of atom i with j = 1..m: r3 per partner, subtracted from gsx,
    !> gsy, gsz of the partners. gam(j) = gammij, ef(j) = erf(gammij*rab).
    subroutine gfnff_k_es_row(m,xi,yi,zi,qi,xj,yj,zj,qj,rab,gam,ef,ex,r3x,r3y,r3z,gsx,gsy,gsz,gacc) &
       &       bind(C,name="gfnff_k_es_row")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi,qi
      real(c_double),intent(in) :: xj(*),yj(*),zj(*),qj(*),rab(*),gam(*),ef(*)
      real(c_double),intent(inout) :: ex(*),r3x(*),r3y(*),r3z(*),gsx(*),gsy(*),gsz(*)
      real(c_double),intent(out) :: gacc(3)
    end subroutine gfnff_k_es_row

    !> EEQ matrix elements of atom i with j = 1..m: ef(j) = erf(gam(j)*r(j)),
    !> acol(j) = ef(j)/r(j).
    subroutine gfnff_k_eeq_row(m,gam,r,ef,acol) bind(C,name="gfnff_k_eeq_row")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),intent(in) :: gam(*),r(*)
      real(c_double),intent(inout) :: ef(*),acol(*)
    end subroutine gfnff_k_eeq_row

    !> D3 pair terms of atom i with m partners (see d3_gradient). The zeta factor of
    !> the pair with partner k is zetai*zeta(k).
    subroutine gfnff_k_d3_row(m,xi,yi,zi,xj,yj,zj,tj,r03c,r04c,rrc,c6,dci,dcj,zetai,zeta,dispscale, &
       &                      ev,di,dj,gx,gy,gz) bind(C,name="gfnff_k_d3_row")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi,zetai,dispscale
      real(c_double),intent(in) :: xj(*),yj(*),zj(*),r03c(*),r04c(*),rrc(*),c6(*),dci(*),dcj(*),zeta(*)
      integer(c_int),intent(in) :: tj(*)
      real(c_double),intent(inout) :: ev(*),di(*),dj(*),gx(*),gy(*),gz(*)
    end subroutine gfnff_k_d3_row

    !> The same for the partners 1..m as they are stored, with the terms added to
    !> them: energies += ev, dEdcn -= dj, (gsx, gsy, gsz) -= (gx, gy, gz).
    subroutine gfnff_k_d3_dense(m,xi,yi,zi,xj,yj,zj,tj,r03c,r04c,rrc,c6,dci,dcj,zetai,zeta,dispscale, &
       &                        ev,di,dj,gx,gy,gz,energies,dEdcn,gsx,gsy,gsz) bind(C,name="gfnff_k_d3_dense")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi,zetai,dispscale
      real(c_double),intent(in) :: xj(*),yj(*),zj(*),r03c(*),r04c(*),rrc(*),c6(*),dci(*),dcj(*),zeta(*)
      integer(c_int),intent(in) :: tj(*)
      real(c_double),intent(inout) :: ev(*),di(*),dj(*),gx(*),gy(*),gz(*)
      real(c_double),intent(inout) :: energies(*),dEdcn(*),gsx(*),gsy(*),gsz(*)
    end subroutine gfnff_k_d3_dense

    !> c6(j) = sum_r gw(r)*u(j,r), dci(j) = sum_r dgw(r)*u(j,r), dcj(j) = sum_r gw(r)*ud(j,r)
    !> for j = 1..m, each sum from zero in the order r = 1..nr; ld is the first
    !> dimension of u and ud.
    subroutine gfnff_k_c6_row(m,nr,gw,dgw,u,ud,ld,c6,dci,dcj) bind(C,name="gfnff_k_c6_row")
      import :: c_int,c_double
      integer(c_int),value :: m,nr,ld
      real(c_double),intent(in) :: gw(*),dgw(*),u(ld,*),ud(ld,*)
      real(c_double),intent(inout) :: c6(*),dci(*),dcj(*)
    end subroutine gfnff_k_c6_row

    !> Terms of the CN gradient of atom i with m partners (see gfnff_logcn_grad).
    subroutine gfnff_k_cn_grad_row(m,xi,yi,zi,xj,yj,zj,r,r0,f,ex,px,py,pz) bind(C,name="gfnff_k_cn_grad_row")
      import :: c_int,c_double
      integer(c_int),value :: m
      real(c_double),value :: xi,yi,zi
      real(c_double),intent(in) :: xj(*),yj(*),zj(*),r(*),r0(*),f(*)
      real(c_double),intent(inout) :: ex(*),px(*),py(*),pz(*)
    end subroutine gfnff_k_cn_grad_row

    !> Bonded three-body terms of n triples: energies and gradients of the three
    !> atoms from distances, strengths and distance vectors, one column of length
    !> ld per quantity (bin: 16 columns, bout: 11; see gfnff_kernels.c). The first
    !> three columns of bin, the squared distances, are filled in by the kernel.
    subroutine gfnff_k_batm(n,ld,bin,bout) bind(C,name="gfnff_k_batm")
      import :: c_int,c_double
      integer(c_int),value :: n,ld
      real(c_double),intent(inout) :: bin(ld,*)
      real(c_double),intent(inout) :: bout(ld,*)
    end subroutine gfnff_k_batm

    !> Angle terms of n angles: alist holds the centre and the two end atoms of each,
    !> vangl the equilibrium angle and the force constant, rcov the covalent radius of
    !> every atom, atcut the damping parameter. Gradients are added to g and energies
    !> to e in the order of the angles, with the values of egbend (see gfnff_kernels.c).
    subroutine gfnff_k_bend(n,alist,vangl,xyz,rcov,atcut,pi,g,e) bind(C,name="gfnff_k_bend")
      import :: c_int,c_double
      integer(c_int),value :: n
      integer(c_int),intent(in) :: alist(3,*)
      real(c_double),intent(in) :: vangl(2,*),xyz(3,*),rcov(*)
      real(c_double),value :: atcut,pi
      real(c_double),intent(inout) :: g(3,*)
      real(c_double),intent(inout) :: e
    end subroutine gfnff_k_bend

    !> The same for n torsion and out-of-plane terms: tlist holds the four atoms and
    !> the kind of each, vtors the angle and the barrier; with the values of egtors.
    subroutine gfnff_k_tors(n,tlist,vtors,xyz,rcov,atcut,pi,g,e) bind(C,name="gfnff_k_tors")
      import :: c_int,c_double
      integer(c_int),value :: n
      integer(c_int),intent(in) :: tlist(5,*)
      real(c_double),intent(in) :: vtors(2,*),xyz(3,*),rcov(*)
      real(c_double),value :: atcut,pi
      real(c_double),intent(inout) :: g(3,*)
      real(c_double),intent(inout) :: e
    end subroutine gfnff_k_tors

    !> 1: angle and torsion terms by gfnff_k_bend and gfnff_k_tors, 0: by the loops
    !> over terms (GFNFF_BONDED=fortran in the environment).
    integer(c_int) function gfnff_k_bonded() bind(C,name="gfnff_k_bonded")
      import :: c_int
    end function gfnff_k_bonded

    !> The number of terms gfnff_k_bend and gfnff_k_tors work on at a time (the block
    !> length for a loop that distributes blocks of terms over threads).
    integer(c_int) function gfnff_k_bonded_block() bind(C,name="gfnff_k_bonded_block")
      import :: c_int
    end function gfnff_k_bonded_block

    !> The hydrogen-bond terms A-H...B of n entries of the first list (abhgfnff_eg1):
    !> hbl(1:3,i) = A, B, H. Adds the gradients to g and the energies to ehb, entry
    !> after entry, as the loop over the list adds what the routine returns, except
    !> that the entries that leave the routine at its first test (expo > 15, zero
    !> energy and gradient) add nothing, which is the same as long as g and ehb
    !> cannot hold -0 (copies of a reduction start at +0). Returns the number of
    !> the other entries. Only for hbalp = 6.
    integer(c_int) function gfnff_k_hb1(n,hbl,at,rad,srab,xyz,q,hbbas,hbaci,hbacut, &
       &                                hblongcut,hbscut,g,ehb) bind(C,name="gfnff_k_hb1")
      import :: c_int,c_double
      integer(c_int),value :: n
      integer(c_int),intent(in) :: hbl(3,*),at(*)
      real(c_double),intent(in) :: rad(*),srab(*),xyz(3,*),q(2,*),hbbas(*),hbaci(*)
      real(c_double),value :: hbacut,hblongcut,hbscut
      real(c_double),intent(inout) :: g(3,*),ehb
    end function gfnff_k_hb1

    !> The default HB terms of n entries of the second list (abhgfnff_eg2new), for the
    !> entries whose B has at most 4 neighbours: st(i) = 1 for those that leave the
    !> routine at its first test (expo > 15: no energy, no gradient), st(i) = 2 for the
    !> others, with the energy in e(i) and in g(:,i) the gradient of A, B, H and of the
    !> neighbours of B in their order, the same numbers as the routine (with the
    !> exponentials of the default build's vector loop, see gfnff_kernels.c). st(i) = 0:
    !> an entry of another kind, of a B with more neighbours, or of a B with nbb
    !> neighbours while bit nbb of nbok is not set. Only for hbalp = 6.
    subroutine gfnff_k_hb2(n,hbl,at,rad,srab,xyz,q,hbbas,hbaci,nb,hbacut,hblongcut,hbscut, &
       &                   hbnbcut,hbabmix,xhaci,nbok,st,e,g) bind(C,name="gfnff_k_hb2")
      import :: c_int,c_double
      integer(c_int),value :: n,nbok
      integer(c_int),intent(in) :: hbl(3,*),at(*),nb(20,*)
      real(c_double),intent(in) :: rad(*),srab(*),xyz(3,*),q(2,*),hbbas(*),hbaci(*)
      real(c_double),value :: hbacut,hblongcut,hbscut,hbnbcut,hbabmix,xhaci
      integer(c_int),intent(out) :: st(*)
      real(c_double),intent(out) :: e(*),g(*)
    end subroutine gfnff_k_hb2

    !> The number of numbers per entry in the gradients of gfnff_k_hb2.
    integer(c_int) function gfnff_k_hb2_ld() bind(C,name="gfnff_k_hb2_ld")
      import :: c_int
    end function gfnff_k_hb2_ld

    !> 1: the HB terms by gfnff_k_hb1 and gfnff_k_hb2, 0: by the loops over the
    !> entries (GFNFF_HB=fortran in the environment).
    integer(c_int) function gfnff_k_hbterms() bind(C,name="gfnff_k_hbterms")
      import :: c_int
    end function gfnff_k_hbterms

    !> The solvent accessible surface of atom iat of the ALPB/GBSA model and its
    !> gradient column dsdrt(:,:,iat), with the numbers of the loop over grid points
    !> in gbsa/sasa.f90 (compute_numsa, compute_w_sp). nnl(1:nno): the neighbours of
    !> the atom; rout, rin: sqrt of trj2(2,:) and trj2(1,:); gxs, gys, gzs: the
    !> directions of the angular grid, and gxf, gyf, gzf the same in single precision,
    !> both padded with NaN up to a multiple of 16 elements; gmax the largest length of
    !> one, gdev the largest deviation of its square from 1.
    !> With compact 0 grads is the whole column (3*nat numbers), with compact 1 only
    !> the atom and then its neighbours nnl(1:nno) (3*(nno+1) numbers).
    function gfnff_k_numsa(iat,nat,nno,nnl,xyz,vdwsa,trj2,rout,rin,wr,ngrid,gxs,gys,gzs,gxf,gyf,gzf, &
       &                   angw,gmax,gdev,ah0,ah1,ah3,tolsesp,grads,compact) &
       &                   bind(C,name="gfnff_k_numsa") result(sasai)
      import :: c_int,c_double,c_float
      integer(c_int),value :: iat,nat,nno,ngrid
      integer(c_int),intent(in) :: nnl(*)
      real(c_double),intent(in) :: xyz(*),vdwsa(*),trj2(*),rout(*),rin(*),gxs(*),gys(*),gzs(*),angw(*)
      real(c_float),intent(in) :: gxf(*),gyf(*),gzf(*)
      real(c_double),value :: wr,gmax,gdev,ah0,ah1,ah3,tolsesp
      real(c_double),intent(inout) :: grads(*)
      integer(c_int),value :: compact
      real(c_double) :: sasai
    end function gfnff_k_numsa

    !> 1: the ALPB/GBSA model uses gfnff_k_numsa and gfnff_k_gb*; 0 (GFNFF_SOLV=fortran
    !> in the environment): its Fortran loops.
    integer(c_int) function gfnff_k_solv() bind(C,name="gfnff_k_solv")
      import :: c_int
    end function gfnff_k_solv

    !> The Born part of the ALPB/GBSA model with the P16 kernel and no salt, with the
    !> numbers of the Fortran loops of gbsa/gbsa.f90, born.f90 and kernel.f90. The
    !> coordinates xyz(3,nat) must be those of update. gfnff_k_gbnn: the neighbour
    !> lists of the surface nnsas, nnlists(1:nnsas(a),a) (update_nnlist_gbsa), returns
    !> the number of pairs within lrcut (nnlistr and ddpair are not made).
    function gfnff_k_gbnn(nat,xyz,lrcut,srcut,nnsas,nnlists) bind(C,name="gfnff_k_gbnn") result(nnrad)
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: xyz(*)
      real(c_double),value :: lrcut,srcut
      integer(c_int),intent(inout) :: nnsas(*),nnlists(*)
      integer(c_int) :: nnrad
    end function gfnff_k_gbnn

    !> Born radii and their derivatives (compute_bornr)
    !> Returns 1 where compute_psi would read r1 undefined (no earlier pair has set it
    !> when a ji term uses the r1 of an earlier pair): the caller then uses the Fortran.
    integer(c_int) function gfnff_k_gbpsi(nat,xyz,lrcut,rho,vdwr,svdw,c1,alp,bet,gam,brad,brdr) &
       &       bind(C,name="gfnff_k_gbpsi")
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: xyz(*),rho(*),vdwr(*),svdw(*)
      real(c_double),value :: lrcut,c1,alp,bet,gam
      real(c_double),intent(inout) :: brad(*),brdr(*)
    end function gfnff_k_gbpsi

    !> The Born matrix amat(nat,nat) of the P16 kernel as update makes it (0 +
    !> addBornMatP16, then 2*hbw on the diagonal if lhb /= 0, then c added to every
    !> element if addc /= 0), but only its upper triangle with the diagonal: the lower
    !> triangle is not written (hbw is not read if lhb is 0)
    subroutine gfnff_k_gbmat(nat,xyz,keps,brad,zo16,lhb,hbw,c,addc,amat) &
        & bind(C,name="gfnff_k_gbmat")
      import :: c_int,c_double
      integer(c_int),value :: nat,lhb,addc
      real(c_double),intent(in) :: xyz(*),brad(*),hbw(*)
      real(c_double),value :: keps,zo16,c
      real(c_double),intent(inout) :: amat(*)
    end subroutine gfnff_k_gbmat

    !> addGradientP16 before its gemv: the Born energy (returned), the gradient of the
    !> pair terms added to grad(3,nat), and dEdbr
    function gfnff_k_gbgrad(nat,xyz,q,keps,brad,zeta,zo16,grad,dedbr) bind(C,name="gfnff_k_gbgrad") &
       &     result(egb)
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: xyz(*),q(*),brad(*)
      real(c_double),value :: keps,zeta,zo16
      real(c_double),intent(inout) :: grad(*),dedbr(*)
      real(c_double) :: egb
    end function gfnff_k_gbgrad

    !> addGradientHBond: the hydrogen-bond energy (returned), its gradient added to grad
    function gfnff_k_gbhb(nat,q,hbw,dhbdw,dsdrt,grad) bind(C,name="gfnff_k_gbhb") result(ghb)
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: q(*),hbw(*),dhbdw(*),dsdrt(*)
      real(c_double),intent(inout) :: grad(*)
      real(c_double) :: ghb
    end function gfnff_k_gbhb

    !> The same without the dense arrays brdr and dsdrt (the numbers of the gemv of
    !> the linked BLAS, see gfnff_kernels.c). gfnff_k_gbcompact: 1 if that can be done
    !> for nat atoms, else 0 (also with GFNFF_GBDENSE=1 in the environment).
    integer(c_int) function gfnff_k_gbcompact(nat) bind(C,name="gfnff_k_gbcompact")
      import :: c_int
      integer(c_int),value :: nat
    end function gfnff_k_gbcompact

    !> gfnff_k_gbpsi, but instead of brdr what makes it: bfac(nat,nat), bdia(3,nat),
    !> bdps(nat)
    integer(c_int) function gfnff_k_gbpsi_c(nat,xyz,lrcut,rho,vdwr,svdw,c1,alp,bet,gam,brad, &
       &       bfac,bdia,bdps) bind(C,name="gfnff_k_gbpsi_c")
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: xyz(*),rho(*),vdwr(*),svdw(*)
      real(c_double),value :: lrcut,c1,alp,bet,gam
      real(c_double),intent(inout) :: brad(*),bfac(*),bdia(*),bdps(*)
    end function gfnff_k_gbpsi_c

    !> dsdr = dsdrt . gam from the compact columns of dsdrt: dsdrc(dsoff(i)+1:dsoff(i+1))
    !> holds the atom i and then its neighbours nnlists(1:nnsas(i),i), three numbers
    !> each.
    subroutine gfnff_k_dsdr(nat,nnsas,nnlists,dsoff,dsdrc,gam,dsdr) bind(C,name="gfnff_k_dsdr")
      import :: c_int,c_double
      integer(c_int),value :: nat
      integer(c_int),intent(in) :: nnsas(*),nnlists(*),dsoff(*)
      real(c_double),intent(in) :: dsdrc(*),gam(*)
      real(c_double),intent(inout) :: dsdr(*)
    end subroutine gfnff_k_dsdr

    !> grad = grad + brdr . dedbr from bfac, bdia, bdps (gfnff_k_gbpsi_c, with the
    !> coordinates xyz)
    subroutine gfnff_k_brgemv(nat,xyz,bfac,bdia,bdps,dedbr,grad) bind(C,name="gfnff_k_brgemv")
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: xyz(*),bfac(*),bdia(*),bdps(*),dedbr(*)
      real(c_double),intent(inout) :: grad(*)
    end subroutine gfnff_k_brgemv

    !> The whole dense dsdrt from its compact columns
    subroutine gfnff_k_gbexpand(nat,nnsas,nnlists,dsoff,dsdrc,dsdrt) bind(C,name="gfnff_k_gbexpand")
      import :: c_int,c_double
      integer(c_int),value :: nat
      integer(c_int),intent(in) :: nnsas(*),nnlists(*),dsoff(*)
      real(c_double),intent(in) :: dsdrc(*)
      real(c_double),intent(inout) :: dsdrt(*)
    end subroutine gfnff_k_gbexpand

    !> gfnff_k_gbhb from the compact columns of dsdrt (the dense array dsdrt is
    !> written only in rare cases, see gfnff_kernels.c)
    function gfnff_k_gbhb_c(nat,q,hbw,dhbdw,nnsas,nnlists,dsoff,dsdrc,dsdrt,grad) &
       &     bind(C,name="gfnff_k_gbhb_c") result(ghb)
      import :: c_int,c_double
      integer(c_int),value :: nat
      real(c_double),intent(in) :: q(*),hbw(*),dhbdw(*),dsdrc(*)
      integer(c_int),intent(in) :: nnsas(*),nnlists(*),dsoff(*)
      real(c_double),intent(inout) :: dsdrt(*),grad(*)
      real(c_double) :: ghb
    end function gfnff_k_gbhb_c
  end interface

end module gfnff_vecmath
