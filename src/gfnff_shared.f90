! This file is part of gfnff.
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

!> One copy of the large read-only tables for all force field objects that hold the
!> same values.
!>
!> A program that runs several calculations of one molecule side by side (CREST: one
!> calculator with its own topology per thread) holds the tables over all atom pairs
!> once per calculator. The energy routine only reads them, but every copy that is read
!> takes its own place in the cache that the threads share. For 200 atoms that is 0.4 MB
!> per thread, of a cache in which the data of eight such calculations does not fit, and
!> what an energy call costs then is the memory it moves.
!>
!> gfnff_shared_real and gfnff_shared_int return a pointer to a stored array with the
!> bits of their argument: an earlier one with the same content or a new copy. Stored
!> arrays are never changed and never freed, so the pointers stay valid when the object
!> they were made for is copied or deleted. At most maxent arrays are stored per kind;
!> after that (or with GFNFF_SHARE=off in the environment) the pointer comes back not
!> associated and the caller reads its own array. Values are the same either way.
module gfnff_shared
  use iso_fortran_env,only:wp => real64,int64
  use gfnff_data_types,only:TGFFTopology
  implicit none
  private

  public :: gfnff_shared_real,gfnff_shared_int,gfnff_share_topology,gfnff_shared_current

  !> arrays stored per kind (two real tables and one integer table per topology)
  integer,parameter :: maxent = 32

  type :: real_entry
    integer(int64) :: key = 0_int64
    real(wp),allocatable :: v(:)
  end type real_entry
  type :: int_entry
    integer(int64) :: key = 0_int64
    integer,allocatable :: v(:)
  end type int_entry

  type(real_entry),target,save :: rtab(maxent)
  type(int_entry),target,save :: itab(maxent)
  integer,save :: nreal = 0,nint = 0
  !> -1: not asked yet, 0: off (GFNFF_SHARE=off), 1: on
  integer,save :: mode = -1

contains

  function gfnff_shared_current(n,topo) result(yes)
!> whether gfnff_share_topology was called for the topology as it is
    integer,intent(in) :: n
    type(TGFFTopology),intent(in) :: topo
    logical :: yes
    yes = topo%sh_tried.and.allocated(topo%eeqalp)
    if (yes) yes = size(topo%eeqalp) .eq. n
    if (yes) yes = all(topo%eeqalp(1:n) .eq. topo%alpeeq(1:n))
  end function gfnff_shared_current

  subroutine gfnff_share_topology(n,topo)
!> The pair tables that the energy routine reads in every call: topo%eeqgam is computed
!> (it depends on the topology only; the energy routine did this division and square root
!> per pair in every call once), and alphanb, bpair and eeqgam are looked up in the stored
!> tables or added to them.
    integer,intent(in) :: n
    type(TGFFTopology),intent(inout) :: topo
    integer :: i,j,k
    topo%sh_tried = .true.
    nullify (topo%sh_alphanb,topo%sh_bpair,topo%sh_eeqgam)
    if (allocated(topo%eeqgam)) deallocate (topo%eeqgam)
    if (allocated(topo%eeqalp)) deallocate (topo%eeqalp)
    allocate (topo%eeqgam(n*(n+1)/2),topo%eeqalp(n))
    topo%eeqalp(1:n) = topo%alpeeq(1:n)
    topo%eeqgam = 0.0_wp
    do i = 2,n
      k = i*(i-1)/2
      !$omp simd
      do j = 1,i-1
        topo%eeqgam(k+j) = 1./sqrt(topo%eeqalp(i)+topo%eeqalp(j))
      end do
    end do
    if (.not.allocated(topo%alphanb).or..not.allocated(topo%bpair)) return
    call gfnff_shared_real(topo%alphanb,topo%sh_alphanb)
    if (associated(topo%sh_alphanb)) call gfnff_shared_int(topo%bpair,topo%sh_bpair)
    if (associated(topo%sh_bpair)) call gfnff_shared_real(topo%eeqgam,topo%sh_eeqgam)
    !> all three or none
    if (associated(topo%sh_eeqgam)) then
      deallocate (topo%eeqgam)
    else
      nullify (topo%sh_alphanb,topo%sh_bpair,topo%sh_eeqgam)
    end if
  end subroutine gfnff_share_topology

  subroutine set_mode()
!> called inside the critical section
    character(len=8) :: val
    integer :: stat,length
    call get_environment_variable('GFNFF_SHARE',val,length,stat)
    if (stat .eq. 0.and.length .eq. 3.and.val(1:3) .eq. 'off') then
      mode = 0
    else
      mode = 1
    end if
  end subroutine set_mode

  subroutine gfnff_shared_real(src,ptr)
    real(wp),intent(in) :: src(:)
    real(wp),pointer,contiguous,intent(out) :: ptr(:)
    integer(int64) :: key
    integer :: i,k,n
    ptr => null()
    n = size(src)
    if (n .le. 0) return
    key = int(n,int64)
    do i = 1,n
      key = ieor(ishftc(key,7),transfer(src(i),key))
    end do
    !$omp critical (gfnff_shared_tables)
    if (mode .lt. 0) call set_mode()
    do k = 1,merge(nreal,0,mode .eq. 1)
      if (rtab(k)%key .ne. key) cycle
      if (size(rtab(k)%v) .ne. n) cycle
      if (.not.same_real(n,rtab(k)%v,src)) cycle
      ptr => rtab(k)%v
      exit
    end do
    if (mode .eq. 1.and..not.associated(ptr).and.nreal .lt. maxent) then
      allocate (rtab(nreal+1)%v(n))
      rtab(nreal+1)%v(:) = src(:)
      rtab(nreal+1)%key = key
      !> only what really has the bits of src is handed out
      if (same_real(n,rtab(nreal+1)%v,src)) then
        nreal = nreal+1
        ptr => rtab(nreal)%v
      else
        deallocate (rtab(nreal+1)%v)
      end if
    end if
    !$omp end critical (gfnff_shared_tables)
  end subroutine gfnff_shared_real

  subroutine gfnff_shared_int(src,ptr)
    integer,intent(in) :: src(:)
    integer,pointer,contiguous,intent(out) :: ptr(:)
    integer(int64) :: key
    integer :: i,k,n
    ptr => null()
    n = size(src)
    if (n .le. 0) return
    key = int(n,int64)
    do i = 1,n
      key = ieor(ishftc(key,7),int(src(i),int64))
    end do
    !$omp critical (gfnff_shared_tables)
    if (mode .lt. 0) call set_mode()
    do k = 1,merge(nint,0,mode .eq. 1)
      if (itab(k)%key .ne. key) cycle
      if (size(itab(k)%v) .ne. n) cycle
      if (.not.same_int(n,itab(k)%v,src)) cycle
      ptr => itab(k)%v
      exit
    end do
    if (mode .eq. 1.and..not.associated(ptr).and.nint .lt. maxent) then
      nint = nint+1
      allocate (itab(nint)%v(n))
      itab(nint)%v(:) = src(:)
      itab(nint)%key = key
      ptr => itab(nint)%v
    end if
    !$omp end critical (gfnff_shared_tables)
  end subroutine gfnff_shared_int

  pure function same_real(n,a,b) result(same)
!> the same bit patterns (not a == b: that holds for 0 and -0 and never for NaN)
    integer,intent(in) :: n
    real(wp),intent(in) :: a(n),b(n)
    logical :: same
    integer(int64) :: d
    integer :: i
    d = 0_int64
    do i = 1,n
      d = ior(d,ieor(transfer(a(i),d),transfer(b(i),d)))
    end do
    same = d .eq. 0_int64
  end function same_real

  pure function same_int(n,a,b) result(same)
    integer,intent(in) :: n
    integer,intent(in) :: a(n),b(n)
    logical :: same
    integer :: i,d
    d = 0
    do i = 1,n
      d = ior(d,ieor(a(i),b(i)))
    end do
    same = d .eq. 0
  end function same_int

end module gfnff_shared
