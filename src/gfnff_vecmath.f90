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

!> Math functions on arrays for the pair loops of the energy and gradient
!> (C code in gfnff_vexp.c and gfnff_verf.c).
module gfnff_vecmath
  use iso_c_binding,only:c_int,c_double
  implicit none
  private
  public :: gfnff_vexp,gfnff_vexp_kind
  public :: gfnff_verf,gfnff_verf_kind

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
  end interface

end module gfnff_vecmath
