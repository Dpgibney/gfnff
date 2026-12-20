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

!> Build options that select between two forms of the code. Each is a constant, so
!> the compiler keeps only the form that is selected.
module gfnff_build
  implicit none
  private

  !> xb_fix (preprocessor GFNFF_XB_FIX), on by default; meson -Dxb_fix=false or
  !> CMake -DWITH_XB_FIX=OFF give the original form.
  !> The list of halogen-bond terms A-X...B keeps a candidate if its squared A...B
  !> distance is not above a cutoff (hbthr2). The original code reads that number at
  !> the packed place B+A*(A-1)/2 of the array over all pairs, which is the place of
  !> the pair (A,B) only for B < A; for B > A it is the squared distance of another
  !> pair, or zero (see xb_cutoff_dist in gfnff_ini2.f90). With xb_fix the cutoff is
  !> tested with the candidate's own distance, as xtb does since version 6.7.0. The
  !> two forms give different lists, and energies, for molecules larger than the
  !> cutoff (11.2 Angstrom at the accuracy used by gfnff_interface) that contain Cl,
  !> Br, I, divalent S, Se, Te or P, As, Sb together with acceptors: the original form
  !> keeps candidates beyond the cutoff (their terms are below 1e-5 kcal/mol) and
  !> drops candidates within it, depending on the numbering of the atoms.
#ifdef GFNFF_XB_FIX
  logical,parameter,public :: xb_fix = .true.
#else
  logical,parameter,public :: xb_fix = .false.
#endif

end module gfnff_build
