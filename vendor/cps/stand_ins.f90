! What sacmft96 calls of other libraries, written for seis from the calls and
! from the layout of SAC files: reading a SAC file, and a plot library that
! draws nothing (sacmft96 also writes its results to text files). Not part of
! Computer Programs in Seismology.

! Read the SAC file `name`: its header and at most `most` samples.
subroutine brsac(unit, most, name, data, status)
  implicit none
  integer :: unit, most, status
  character(*) :: name
  real :: data(most)
  real :: real_words(70)
  integer :: whole_words(40)
  character(4) :: text_words(48)
  common /sachdr/ real_words, whole_words, text_words
  open (unit, file=name, access='stream', form='unformatted', &
        status='old', action='read', iostat=status)
  if (status /= 0) return
  read (unit, iostat=status) real_words, whole_words, text_words
  if (status == 0) read (unit, iostat=status) data(:min(most, whole_words(10)))
  close (unit)
end subroutine

! The header's numbers and texts by name; an unknown name stops the program.
subroutine getfhv(name, value, status)
  implicit none
  character(*) :: name
  real :: value, real_words(70)
  integer :: status, whole_words(40), i
  character(4) :: text_words(48)
  common /sachdr/ real_words, whole_words, text_words
  character(5), parameter :: names(14) = [character(5) :: 'DELTA', 'B', 'O', &
    'STLA', 'STLO', 'EVLA', 'EVLO', 'USER1', 'USER2', 'DIST', 'AZ', 'BAZ', &
    'GCARC', 'E']
  integer, parameter :: at(14) = [1, 6, 8, 32, 33, 36, 37, 42, 43, 51, 52, 53, 54, 7]
  i = findloc(names, name, dim=1)
  if (i == 0) error stop 'getfhv: unknown name'
  value = real_words(at(i))
  status = merge(1336, 0, value == -12345.0)
end subroutine

subroutine getnhv(name, value, status)
  implicit none
  character(*) :: name
  real :: real_words(70)
  integer :: value, status, whole_words(40), i
  character(4) :: text_words(48)
  common /sachdr/ real_words, whole_words, text_words
  character(6), parameter :: names(5) = &
    [character(6) :: 'NZYEAR', 'NZJDAY', 'NZHOUR', 'NZMIN', 'NPTS']
  integer, parameter :: at(5) = [1, 2, 3, 4, 10]
  i = findloc(names, name, dim=1)
  if (i == 0) error stop 'getnhv: unknown name'
  value = whole_words(at(i))
  status = merge(1336, 0, value == -12345)
end subroutine

subroutine getkhv(name, value, status)
  implicit none
  character(*) :: name, value
  real :: real_words(70)
  integer :: status, whole_words(40), first
  character(4) :: text_words(48)
  common /sachdr/ real_words, whole_words, text_words
  first = findloc([character(6) :: 'KSTNM', 'KCMPNM'], name, dim=1)
  if (first == 0) error stop 'getkhv: unknown name'
  first = merge(1, 41, first == 1)
  value = text_words(first)//text_words(first + 1)
  status = 0
end subroutine

! Filtered records are written with an option that seis does not use.
subroutine newhdr()
  error stop 'newhdr: no SAC files are written'
end subroutine
subroutine setfhv()
end subroutine
subroutine wsac1()
end subroutine

subroutine pinitf()
end subroutine
subroutine pend()
end subroutine
subroutine newpen()
end subroutine
subroutine plot()
end subroutine
subroutine number()
end subroutine
subroutine gbox()
end subroutine
subroutine gsolid()
end subroutine
subroutine shader()
end subroutine
subroutine dolinx()
end subroutine
subroutine doliny()
end subroutine
subroutine dologx()
end subroutine
subroutine dology()
end subroutine
subroutine farb2d()
end subroutine
