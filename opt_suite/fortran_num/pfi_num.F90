! Phase 2 Fortran Numerical Optimization Suite (pfi_num.F90)
! Implements 6 Poisson solvers x N1_EXTRAP x N2_MIXED_FP32 x N3_FLUX_FUSE = 48 combinations
! Hoisted single OpenMP parallel region + C11 128B-aligned sense-reversing spin-barrier
! Keeps FortranExperiments/PFI95OMPL_fast.f90 completely untouched.

module fftw3_iface
  use, intrinsic :: iso_c_binding
  implicit none
  include 'fftw3.f03'
end module fftw3_iface

module spin_barrier_iface
  use, intrinsic :: iso_c_binding
  implicit none
  interface
    subroutine spin_barrier_reset() bind(C, name='spin_barrier_reset')
    end subroutine spin_barrier_reset

    subroutine spin_barrier_wait(nthreads, local_sense) bind(C, name='spin_barrier_wait')
      import :: C_INT
      integer(C_INT), value :: nthreads
      integer(C_INT), intent(inout) :: local_sense
    end subroutine spin_barrier_wait
  end interface
end module spin_barrier_iface

module pfi_num_core
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: int64, output_unit
  use omp_lib
  use fftw3_iface
  use spin_barrier_iface
  implicit none

  integer, parameter :: dp = kind(1.0d0)
  integer, parameter :: sp = kind(1.0e0)
  integer, parameter :: MAX_T = 16

  ! Benchmark problem parameters (matching opt_suite/spec.py and PFI95OMPL_fast.f90)
  integer, parameter :: NX = 199
  integer, parameter :: MY = 399
  integer, parameter :: NXM = NX + 2      ! 201
  integer, parameter :: MYM = MY + 2      ! 401
  integer, parameter :: IBL = 20
  integer, parameter :: IA_JET = 120
  integer, parameter :: IB_JET = 130

  real(dp), parameter :: XMIN = -20.0_dp
  real(dp), parameter :: XMAX =  20.0_dp
  real(dp), parameter :: YMIN =   1.0_dp
  real(dp), parameter :: YMAX =  11.0_dp
  real(dp), parameter :: RE_VAL = 1600.0_dp
  real(dp), parameter :: A_CIRC = 1.5_dp
  real(dp), parameter :: DT_VAL = 0.001_dp
  real(dp), parameter :: TOL_VAL = 1.0e-6_dp
  real(dp), parameter :: C0_JET = 0.01_dp
  real(dp), parameter :: FREQ_JET = 0.06_dp
  real(dp), parameter :: FORTRAN_PI = 3.14159265358979_dp
  real(dp), parameter :: PI_EXACT = 3.1415926535897932384626433832795_dp

  ! Solver IDs
  integer, parameter :: SOLVER_JACOBI     = 1
  integer, parameter :: SOLVER_RBSOR      = 2
  integer, parameter :: SOLVER_LINESOR    = 3
  integer, parameter :: SOLVER_MG         = 4
  integer, parameter :: SOLVER_DST_THOMAS = 5
  integer, parameter :: SOLVER_DST2D      = 6

  ! 128-byte cache-line aligned leading dimensions for Apple Silicon
  integer, parameter :: LD_DST   = 224  ! 224*8=1792=14*128B, 224*4=896=7*128B
  integer, parameter :: LD_Y64   = 400  ! 400*8=3200=25*128B
  integer, parameter :: LD_Y32   = 416  ! 416*4=1664=13*128B

  ! Packed Red/Black & Even/Odd dimensions (128B cache-line padded!)
  integer, parameter :: NRB       = 100
  integer, parameter :: N_EVEN_LS = 100
  integer, parameter :: N_ODD_LS  = 99
  integer, parameter :: LD_LS     = 112  ! 112*8=896=7*128B, 112*4=448B

  ! Multigrid 4-level exact nested hierarchy (128B cache-line padded!)
  integer, parameter :: MG_N0 = 199, MG_M0 = 399, MG_NE0 = 99, MG_NO0 = 100, MG_LD0 = 112
  integer, parameter :: MG_N1 =  99, MG_M1 = 199, MG_NE1 = 49, MG_NO1 =  50, MG_LD1 =  64
  integer, parameter :: MG_N2 =  49, MG_M2 =  99, MG_NE2 = 24, MG_NO2 =  25
  integer, parameter :: MG_N3 =  24, MG_M3 =  49

  ! Grid & physical scalars
  real(dp) :: dx, dy, dx2, dy2, dxx, dyy, inv_dx2, inv_dy2, inv_2dyy
  real(dp) :: kappa2, kappaA, diag_coeff, inv_kappa2, beta_line
  real(dp) :: cx2, cy2, alphaX, alphaY, alpha_val
  real(dp) :: omega_rbsor, omega_linesor
  real(sp) :: kappa2_sp, kappaA_sp, diag_coeff_sp, inv_kappa2_sp
  real(sp) :: omega_rbsor_sp, omega_linesor_sp

  ! Thread partitions (configured for active n_threads)
  integer :: n_threads_active = 1
  integer :: jy_s(MAX_T), jy_e(MAX_T)           ! interior j = 2..MY+1
  integer :: j1_s(MAX_T), j1_e(MAX_T)           ! 1-based interior j = 1..MY
  integer :: jall_s(MAX_T), jall_e(MAX_T)       ! full j = 1..MYM
  integer :: kx_s(MAX_T), kx_e(MAX_T)           ! interior k = 1..NX
  integer :: ke_ls_s(MAX_T), ke_ls_e(MAX_T)     ! LineSOR even k = 1..100
  integer :: ko_ls_s(MAX_T), ko_ls_e(MAX_T)     ! LineSOR odd  k = 1..99
  integer :: mg0_ke_s(MAX_T), mg0_ke_e(MAX_T)   ! MG L0 even k = 1..99
  integer :: mg0_ko_s(MAX_T), mg0_ko_e(MAX_T)   ! MG L0 odd  k = 1..100
  integer :: mg0_m_s(MAX_T),  mg0_m_e(MAX_T)    ! MG L0 rows j = 1..399
  integer :: mg1_ke_s(MAX_T), mg1_ke_e(MAX_T)   ! MG L1 even k = 1..49
  integer :: mg1_ko_s(MAX_T), mg1_ko_e(MAX_T)   ! MG L1 odd  k = 1..50
  integer :: mg1_m_s(MAX_T),  mg1_m_e(MAX_T)    ! MG L1 rows j = 1..199

  ! Double-buffered 128B-padded per-thread reduction scratch (16*8=128B, 32*4=128B)
  real(dp) :: tred64(16, MAX_T, 0:1)
  real(sp) :: tred32(32, MAX_T, 0:1)

  ! Precomputed grid arrays
  real(dp) :: x_grid(NXM), y_grid(MYM)
  real(dp) :: DM(NXM, MYM), DM2(NXM, MYM), inv_DM(NXM, MYM), inv_DM2(NXM, MYM)
  real(dp) :: c_diag(NXM, MYM), dxx_DM2(NXM, MYM)
  real(dp) :: inv_dx2_DM(NXM, MYM), inv_dy2_DM(NXM, MYM)
  real(dp) :: side_ratio_L(MYM), side_ratio_R(MYM)
  real(dp) :: jet_psi_coeff(NXM), jet_dm1(NXM)
  real(dp) :: top_psi(NXM), top_u(NXM), top_v(NXM), top_uhat(NXM), top_vhat(NXM)
  real(dp) :: left_psi(MYM), left_u(MYM), left_v(MYM), left_uhat(MYM), left_vhat(MYM)
  real(dp) :: right_psi(MYM), right_u(MYM), right_v(MYM), right_uhat(MYM), right_vhat(MYM)

  ! Simulation fields (Omega ping-pong in slot 0:1)
  real(dp), allocatable :: Omega_ab(:,:,:)
  real(dp), allocatable :: Psi(:,:), Psi_prev(:,:)
  real(dp), allocatable :: u_field(:,:), v_field(:,:)
  real(dp), allocatable :: u_out(:,:), v_out(:,:)

  ! Jacobi workspaces
  real(dp), allocatable :: jac_buf(:,:), rhs64(:,:)
  real(sp), allocatable :: jac_d32(:,:,:), rhs32(:,:)

  ! RBSOR packed workspaces (0:NRB, 1:MYM)
  real(dp), allocatable :: rb_R64(:,:), rb_B64(:,:), rb_sR64(:,:), rb_sB64(:,:)
  real(sp), allocatable :: rb_R32(:,:), rb_B32(:,:), rb_sR32(:,:), rb_sB32(:,:)

  ! Y-Line SOR packed workspaces
  real(dp), allocatable :: ls_Pe64(:,:), ls_Po64(:,:), ls_se64(:,:), ls_so64(:,:)
  real(sp), allocatable :: ls_Pe32(:,:), ls_Po32(:,:), ls_se32(:,:), ls_so32(:,:)
  real(dp) :: inv_d_line64(MYM)
  real(sp) :: inv_d_line32(MYM)

  ! Multigrid workspaces (FP64, 128B-aligned leading dims on L0 & L1!)
  real(dp) :: mg_ue0_64(0:MG_LD0-1, 0:MG_M0+1), mg_uo0_64(1:MG_LD0, 0:MG_M0+1)
  real(dp) :: mg_fe0_64(1:MG_LD0, 1:MG_M0),     mg_fo0_64(1:MG_LD0, 1:MG_M0)
  real(dp) :: mg_ue1_64(0:MG_LD1-1, 0:MG_M1+1), mg_uo1_64(1:MG_LD1, 0:MG_M1+1)
  real(dp) :: mg_fe1_64(1:MG_LD1, 1:MG_M1),     mg_fo1_64(1:MG_LD1, 1:MG_M1)
  real(dp) :: mg_ue2_64(0:MG_NO2, 0:MG_M2+1),   mg_uo2_64(1:MG_NO2, 0:MG_M2+1)
  real(dp) :: mg_fe2_64(1:MG_NE2, 1:MG_M2),     mg_fo2_64(1:MG_NO2, 1:MG_M2)
  real(dp) :: mg_u3_64(0:MG_N3+1, 0:MG_M3+1),   mg_f3_64(1:MG_N3, 1:MG_M3)
  real(dp) :: mg_uc1_64(0:MG_N1+1, 0:MG_M1+1),  mg_uc2_64(0:MG_N2+1, 0:MG_M2+1)
  real(dp) :: mg_re0_64(1:MG_LD0, 1:MG_M0),     mg_re1_64(1:MG_LD1, 1:MG_M1), mg_re2_64(1:MG_NE2, 1:MG_M2)
  real(dp) :: mg_S3_fwd64(MG_N3, MG_N3), mg_S3_inv64(MG_N3, MG_N3), mg_inv_d3_64(MG_N3, MG_M3)
  real(dp) :: mg_w3_64(MG_N3, MG_M3)

  ! Multigrid workspaces (FP32, 128B-aligned leading dims on L0 & L1!)
  real(sp) :: mg_ue0_32(0:MG_LD0-1, 0:MG_M0+1), mg_uo0_32(1:MG_LD0, 0:MG_M0+1)
  real(sp) :: mg_fe0_32(1:MG_LD0, 1:MG_M0),     mg_fo0_32(1:MG_LD0, 1:MG_M0)
  real(sp) :: mg_ue1_32(0:MG_LD1-1, 0:MG_M1+1), mg_uo1_32(1:MG_LD1, 0:MG_M1+1)
  real(sp) :: mg_fe1_32(1:MG_LD1, 1:MG_M1),     mg_fo1_32(1:MG_LD1, 1:MG_M1)
  real(sp) :: mg_ue2_32(0:MG_NO2, 0:MG_M2+1),   mg_uo2_32(1:MG_NO2, 0:MG_M2+1)
  real(sp) :: mg_fe2_32(1:MG_NE2, 1:MG_M2),     mg_fo2_32(1:MG_NO2, 1:MG_M2)
  real(sp) :: mg_u3_32(0:MG_N3+1, 0:MG_M3+1),   mg_f3_32(1:MG_N3, 1:MG_M3)
  real(sp) :: mg_uc1_32(0:MG_N1+1, 0:MG_M1+1),  mg_uc2_32(0:MG_N2+1, 0:MG_M2+1)
  real(sp) :: mg_re0_32(1:MG_LD0, 1:MG_M0),     mg_re1_32(1:MG_LD1, 1:MG_M1), mg_re2_32(1:MG_NE2, 1:MG_M2)
  real(sp) :: mg_S3_fwd32(MG_N3, MG_N3), mg_S3_inv32(MG_N3, MG_N3), mg_inv_d3_32(MG_N3, MG_M3)
  real(sp) :: mg_w3_32(MG_N3, MG_M3)

  ! DST-Thomas & Fused Parallel DST2D FFTW resources
  type(C_PTR) :: dst_ptr64 = C_NULL_PTR, dst_ptr32 = C_NULL_PTR
  type(C_PTR) :: dst_yptr64 = C_NULL_PTR, dst_yptr32 = C_NULL_PTR
  type(C_PTR) :: plan_x64(MAX_T) = C_NULL_PTR, plan_x32(MAX_T) = C_NULL_PTR
  type(C_PTR) :: plan_y64 = C_NULL_PTR, plan_y32 = C_NULL_PTR
  real(C_DOUBLE), pointer, contiguous :: dst_buf64(:,:) => null()
  real(C_FLOAT),  pointer, contiguous :: dst_buf32(:,:) => null()
  real(C_DOUBLE), pointer, contiguous :: dst_ycol64(:,:) => null()
  real(C_FLOAT),  pointer, contiguous :: dst_ycol32(:,:) => null()
  real(dp) :: dst1d_inv_d64(LD_DST, MY)
  real(sp) :: dst1d_inv_d32(LD_DST, MY)
  ! Transposed inv_denom(MY, NX) so Y-pass spectral multiply is unit-stride in L1!
  real(dp) :: dst2d_inv_denT64(MY, NX)
  real(sp) :: dst2d_inv_denT32(MY, NX)

  ! Diagnostics
  integer :: diag_refinement_passes_total = 0

contains

  real(dp) function wall_seconds() result(sec)
    integer(int64) :: cnt, rate
    call system_clock(cnt, rate)
    sec = real(cnt, dp) / real(rate, dp)
  end function wall_seconds

  subroutine partition_range(lo, hi, nt, starts, ends)
    integer, intent(in)  :: lo, hi, nt
    integer, intent(out) :: starts(MAX_T), ends(MAX_T)
    integer :: n, base, rem, t, cur, len_t
    n = hi - lo + 1
    base = n / nt
    rem  = mod(n, nt)
    cur  = lo
    do t = 1, nt
      len_t = base + merge(1, 0, t <= rem)
      starts(t) = cur
      ends(t)   = cur + len_t - 1
      cur = ends(t) + 1
    end do
  end subroutine partition_range

  subroutine partition_aligned(lo, hi, nt, blk, starts, ends)
    ! Partition [lo..hi] into nt chunks aligned to multiples of blk (eliminates 128B false sharing!)
    integer, intent(in)  :: lo, hi, nt, blk
    integer, intent(out) :: starts(MAX_T), ends(MAX_T)
    integer :: n, nblk, base_b, rem_b, t, cur, b_t
    n = hi - lo + 1
    nblk = (n + blk - 1) / blk
    base_b = nblk / nt
    rem_b  = mod(nblk, nt)
    cur = lo
    do t = 1, nt
      b_t = base_b + merge(1, 0, t <= rem_b)
      if (b_t <= 0 .or. cur > hi) then
        starts(t) = hi + 1
        ends(t)   = hi
      else
        starts(t) = cur
        ends(t)   = min(hi, cur + b_t * blk - 1)
        cur = ends(t) + 1
      end if
    end do
  end subroutine partition_aligned

  subroutine partition_aligned0(hi, nt, blk, starts, ends)
    ! Partition [1..hi] for a 0-based array (0:LD-1) so every chunk starts on a multiple of blk!
    ! Chunk 1: [1..blk-1], Chunk 2: [blk..2*blk-1], ... -> ZERO 128B false sharing!
    integer, intent(in)  :: hi, nt, blk
    integer, intent(out) :: starts(MAX_T), ends(MAX_T)
    integer :: nblk, base_b, rem_b, t, cur_b, b_t, lo_idx, hi_idx
    nblk = (hi + blk) / blk   ! blocks 0, 1, ..., nblk-1 cover 0..nblk*blk-1
    base_b = nblk / nt
    rem_b  = mod(nblk, nt)
    cur_b  = 0
    do t = 1, nt
      b_t = base_b + merge(1, 0, t <= rem_b)
      lo_idx = max(1, cur_b * blk)
      hi_idx = min(hi, (cur_b + b_t) * blk - 1)
      if (b_t <= 0 .or. lo_idx > hi) then
        starts(t) = hi + 1
        ends(t)   = hi
      else
        starts(t) = lo_idx
        ends(t)   = hi_idx
      end if
      cur_b = cur_b + b_t
    end do
  end subroutine partition_aligned0

  subroutine init_partitions(nt)
    integer, intent(in) :: nt
    integer :: t
    n_threads_active = nt
    call partition_range(2, MY + 1, nt, jy_s, jy_e)
    do t = 1, nt
      j1_s(t) = jy_s(t) - 1
      j1_e(t) = jy_e(t) - 1
    end do
    call partition_range(1, MYM, nt, jall_s, jall_e)
    call partition_aligned(1, NX, nt, 16, kx_s, kx_e)
    ! ls_Pe is 1-based (1:LD_LS), ls_Po is 0-based (0:LD_LS-1)
    call partition_aligned(1, N_EVEN_LS, nt, 16, ke_ls_s, ke_ls_e)
    call partition_aligned0(N_ODD_LS,  nt, 16, ko_ls_s, ko_ls_e)
    ! mg_ue is 0-based (0:LD-1), mg_uo is 1-based (1:LD)
    call partition_aligned0(MG_NE0, nt, 16, mg0_ke_s, mg0_ke_e)
    call partition_aligned(1, MG_NO0, nt, 16, mg0_ko_s, mg0_ko_e)
    call partition_range(1, MG_M0,  nt, mg0_m_s,  mg0_m_e)
    call partition_aligned0(MG_NE1, nt, 16, mg1_ke_s, mg1_ke_e)
    call partition_aligned(1, MG_NO1, nt, 16, mg1_ko_s, mg1_ko_e)
    call partition_range(1, MG_M1,  nt, mg1_m_s,  mg1_m_e)
  end subroutine init_partitions

  subroutine init_grid_and_constants(omega_line_override)
    real(dp), intent(in) :: omega_line_override
    integer :: i, j, k, l
    real(dp) :: amewa, xp, prim, rho_j, rho_line, s_k, lam_x, lam_y, bk, scale_2d
    real(dp) :: s_norm

    dx = abs(XMAX - XMIN) / real(NX + 1, dp)
    dy = abs(YMAX - YMIN) / real(MY + 1, dp)
    dx2 = 2.0_dp * dx
    dy2 = 2.0_dp * dy
    dxx = dx * dx
    dyy = dy * dy
    inv_dx2 = 1.0_dp / dx2
    inv_dy2 = 1.0_dp / dy2
    inv_2dyy = 1.0_dp / (2.0_dp * dyy)

    x_grid(1) = XMIN
    x_grid(NXM) = XMAX
    do i = 2, NX + 1
      x_grid(i) = XMIN + dx * real(i - 1, dp)
    end do

    y_grid(1) = YMIN
    y_grid(MYM) = YMAX
    do j = 2, MY + 1
      y_grid(j) = YMIN + dy * real(j - 1, dp)
    end do

    kappa2 = (dx / dy)**2
    kappaA = 1.0_dp / (2.0_dp * (1.0_dp + kappa2))
    diag_coeff = 2.0_dp * (1.0_dp + kappa2)
    inv_kappa2 = 1.0_dp / kappa2
    beta_line = 2.0_dp + 2.0_dp * inv_kappa2

    cx2 = 0.5_dp * DT_VAL / dx
    cy2 = 0.5_dp * DT_VAL / dy
    alphaX = DT_VAL / (dxx * RE_VAL)
    alphaY = DT_VAL / (dyy * RE_VAL)
    alpha_val = 2.0_dp * alphaX + 2.0_dp * alphaY

    ! Optimal point RB-SOR omega
    rho_j = (cos(PI_EXACT / real(NX + 1, dp)) + kappa2 * cos(PI_EXACT / real(MY + 1, dp))) / (1.0_dp + kappa2)
    omega_rbsor = 2.0_dp / (1.0_dp + sqrt(1.0_dp - rho_j * rho_j))

    ! Optimal Y-Line RB-SOR omega (empirically tuned for 20-step boundary-layer error spectrum;
    ! analytical global asymptotic value is ~1.87852, while 1.80 cuts iterations ~35% on both E0 & E1!)
    if (omega_line_override > 0.0_dp) then
      omega_linesor = omega_line_override
    else
      omega_linesor = 1.80_dp
    end if

    kappa2_sp = real(kappa2, sp)
    kappaA_sp = real(kappaA, sp)
    diag_coeff_sp = real(diag_coeff, sp)
    inv_kappa2_sp = real(inv_kappa2, sp)
    omega_rbsor_sp = real(omega_rbsor, sp)
    omega_linesor_sp = real(omega_linesor, sp)

    do j = 1, MYM
      do i = 1, NXM
        DM2(i, j) = x_grid(i) * x_grid(i) + y_grid(j) * y_grid(j)
        DM(i, j) = sqrt(DM2(i, j))
        inv_DM(i, j) = 1.0_dp / DM(i, j)
        inv_DM2(i, j) = 1.0_dp / DM2(i, j)
        c_diag(i, j) = 1.0_dp - alpha_val * inv_DM2(i, j)
        dxx_DM2(i, j) = dxx * DM2(i, j)
        inv_dx2_DM(i, j) = inv_dx2 * inv_DM(i, j)
        inv_dy2_DM(i, j) = inv_dy2 * inv_DM(i, j)
      end do
    end do

    do j = 1, MYM
      side_ratio_L(j) = DM(1, j) / DM(2, j)
      side_ratio_R(j) = DM(NXM, j) / DM(NX + 1, j)
      left_psi(j)  = (x_grid(1) + A_CIRC) * (y_grid(j) - 1.0_dp)
      left_u(j)    = (x_grid(1) + A_CIRC) * inv_DM(1, j)
      left_v(j)    = -(y_grid(j) - 1.0_dp) * inv_DM(1, j)
      left_uhat(j) = x_grid(1) + A_CIRC
      left_vhat(j) = -(y_grid(j) - 1.0_dp)

      right_psi(j)  = (x_grid(NXM) + A_CIRC) * (y_grid(j) - 1.0_dp)
      right_u(j)    = (x_grid(NXM) + A_CIRC) * inv_DM(NXM, j)
      right_v(j)    = -(y_grid(j) - 1.0_dp) * inv_DM(NXM, j)
      right_uhat(j) = x_grid(NXM) + A_CIRC
      right_vhat(j) = -(y_grid(j) - 1.0_dp)
    end do

    amewa = real(IA_JET - ((NX + 1) / 2 + 1), dp) * dx
    jet_psi_coeff = 0.0_dp
    do i = 1, NXM
      jet_dm1(i) = sqrt(x_grid(i) * x_grid(i) + 1.0_dp)
      if (i >= IA_JET .and. i <= IB_JET) then
        xp = x_grid(i)
        prim = -0.5_dp * amewa * sqrt(amewa * amewa + 1.0_dp) - 0.5_dp * sinh(amewa) &
               + 0.5_dp * xp * sqrt(xp * xp + 1.0_dp) + 0.5_dp * sinh(xp)
        jet_psi_coeff(i) = -C0_JET * prim
      end if
      top_psi(i)  = (x_grid(i) + A_CIRC) * (y_grid(MYM) - 1.0_dp)
      top_u(i)    = (x_grid(i) + A_CIRC) * inv_DM(i, MYM)
      top_v(i)    = -(y_grid(MYM) - 1.0_dp) * inv_DM(i, MYM)
      top_uhat(i) = x_grid(i) + A_CIRC
      top_vhat(i) = -(y_grid(MYM) - 1.0_dp)
    end do
    do i = IB_JET + 1, NXM
      jet_psi_coeff(i) = jet_psi_coeff(IB_JET)
    end do

    ! Precompute 1D Thomas LU factors for Y-Line SOR and MG (tridiag(-1, beta_line, -1))
    inv_d_line64 = 0.0_dp
    inv_d_line64(1) = 1.0_dp / beta_line
    do j = 2, MY
      inv_d_line64(j) = 1.0_dp / (beta_line - inv_d_line64(j - 1))
    end do
    inv_d_line32 = real(inv_d_line64, sp)

    ! Precompute MG Level 3 (24 x 49) exact 1D DST-I + Thomas tables
    s_norm = sqrt(2.0_dp / real(MG_N3 + 1, dp))
    do i = 1, MG_N3
      do k = 1, MG_N3
        mg_S3_inv64(k, i) = s_norm * sin(PI_EXACT * real(k * i, dp) / real(MG_N3 + 1, dp))
        mg_S3_fwd64(k, i) = inv_kappa2 * mg_S3_inv64(k, i)
      end do
    end do
    mg_S3_inv32 = real(mg_S3_inv64, sp)
    mg_S3_fwd32 = real(mg_S3_fwd64, sp)

    do k = 1, MG_N3
      s_k = sin(0.5_dp * PI_EXACT * real(k, dp) / real(MG_N3 + 1, dp))
      bk = 2.0_dp + 4.0_dp * inv_kappa2 * s_k * s_k
      mg_inv_d3_64(k, 1) = 1.0_dp / bk
      do j = 2, MG_M3
        mg_inv_d3_64(k, j) = 1.0_dp / (bk - mg_inv_d3_64(k, j - 1))
      end do
    end do
    mg_inv_d3_32 = real(mg_inv_d3_64, sp)

    ! Precompute DST-Thomas (199 x 399) Thomas LU factors for each x-mode k=1..NX
    dst1d_inv_d64 = 0.0_dp
    do k = 1, NX
      s_k = sin(0.5_dp * PI_EXACT * real(k, dp) / real(NX + 1, dp))
      bk = 2.0_dp + 4.0_dp * inv_kappa2 * s_k * s_k
      dst1d_inv_d64(k, 1) = 1.0_dp / bk
      do j = 2, MY
        dst1d_inv_d64(k, j) = 1.0_dp / (bk - dst1d_inv_d64(k, j - 1))
      end do
    end do
    dst1d_inv_d32 = real(dst1d_inv_d64, sp)

    ! Precompute DST-2D positive inverse eigenvalues (matches spec.py 2-2*cos exactly!)
    ! Stored transposed (MY, NX) for unit-stride L1 spectral multiply in Y-pass!
    scale_2d = 4.0_dp * real(NX + 1, dp) * real(MY + 1, dp)
    do k = 1, NX
      lam_x = 2.0_dp - 2.0_dp * cos(PI_EXACT * real(k, dp) / real(NX + 1, dp))
      do l = 1, MY
        lam_y = 2.0_dp - 2.0_dp * cos(PI_EXACT * real(l, dp) / real(MY + 1, dp))
        dst2d_inv_denT64(l, k) = 1.0_dp / (scale_2d * (lam_x + kappa2 * lam_y))
      end do
    end do
    dst2d_inv_denT32 = real(dst2d_inv_denT64, sp)

    ! Allocate core fields
    allocate(Omega_ab(NXM, MYM, 0:1))
    allocate(Psi(NXM, MYM), Psi_prev(NXM, MYM))
    allocate(u_field(NXM, MYM), v_field(NXM, MYM))
    allocate(u_out(NXM, MYM), v_out(NXM, MYM))
  end subroutine init_grid_and_constants

  subroutine init_solver_resources(solver_id, mixed_flag, plan_time_ms)
    integer, intent(in) :: solver_id, mixed_flag
    real(dp), intent(out) :: plan_time_ms
    real(dp) :: t0, t1
    integer :: t, nt
    integer(C_INT) :: n_arr(1), embed_arr(1), howmany_t
    integer(C_FFTW_R2R_KIND) :: kind_arr(1)

    plan_time_ms = 0.0_dp
    nt = n_threads_active

    select case (solver_id)
    case (SOLVER_JACOBI)
      if (mixed_flag == 0) then
        allocate(jac_buf(NXM, MYM), rhs64(NXM, MYM))
      else
        allocate(jac_d32(NXM, MYM, 0:1), rhs32(NXM, MYM))
      end if

    case (SOLVER_RBSOR)
      if (mixed_flag == 0) then
        allocate(rb_R64(0:NRB, MYM), rb_B64(0:NRB, MYM))
        allocate(rb_sR64(1:NRB, MYM), rb_sB64(1:NRB, MYM))
      else
        allocate(rb_R32(0:NRB, MYM), rb_B32(0:NRB, MYM))
        allocate(rb_sR32(1:NRB, MYM), rb_sB32(1:NRB, MYM))
      end if

    case (SOLVER_LINESOR)
      if (mixed_flag == 0) then
        allocate(ls_Pe64(1:LD_LS, MYM), ls_Po64(0:LD_LS-1, MYM))
        allocate(ls_se64(1:LD_LS, MYM), ls_so64(1:LD_LS, MYM))
        ls_Pe64 = 0.0_dp; ls_Po64 = 0.0_dp; ls_se64 = 0.0_dp; ls_so64 = 0.0_dp
      else
        allocate(ls_Pe32(1:LD_LS, MYM), ls_Po32(0:LD_LS-1, MYM))
        allocate(ls_se32(1:LD_LS, MYM), ls_so32(1:LD_LS, MYM))
        ls_Pe32 = 0.0_sp; ls_Po32 = 0.0_sp; ls_se32 = 0.0_sp; ls_so32 = 0.0_sp
      end if

    case (SOLVER_MG)
      mg_ue0_64 = 0.0_dp; mg_uo0_64 = 0.0_dp
      mg_ue1_64 = 0.0_dp; mg_uo1_64 = 0.0_dp
      mg_ue2_64 = 0.0_dp; mg_uo2_64 = 0.0_dp
      mg_u3_64  = 0.0_dp; mg_uc1_64 = 0.0_dp; mg_uc2_64 = 0.0_dp
      mg_ue0_32 = 0.0_sp; mg_uo0_32 = 0.0_sp
      mg_ue1_32 = 0.0_sp; mg_uo1_32 = 0.0_sp
      mg_ue2_32 = 0.0_sp; mg_uo2_32 = 0.0_sp
      mg_u3_32  = 0.0_sp; mg_uc1_32 = 0.0_sp; mg_uc2_32 = 0.0_sp

    case (SOLVER_DST_THOMAS, SOLVER_DST2D)
      n_arr(1) = NX
      embed_arr(1) = LD_DST
      kind_arr(1) = FFTW_RODFT00
      t0 = wall_seconds()
      if (mixed_flag == 0) then
        dst_ptr64 = fftw_alloc_real(int(LD_DST * MY, C_SIZE_T))
        call c_f_pointer(dst_ptr64, dst_buf64, [LD_DST, MY])
        dst_buf64 = 0.0_dp
        do t = 1, nt
          howmany_t = int(j1_e(t) - j1_s(t) + 1, C_INT)
          plan_x64(t) = fftw_plan_many_r2r(1_C_INT, n_arr, howmany_t, &
              dst_buf64(:, j1_s(t):j1_e(t)), embed_arr, 1_C_INT, int(LD_DST, C_INT), &
              dst_buf64(:, j1_s(t):j1_e(t)), embed_arr, 1_C_INT, int(LD_DST, C_INT), &
              kind_arr, FFTW_MEASURE)
        end do
        if (solver_id == SOLVER_DST2D) then
          dst_yptr64 = fftw_alloc_real(int(LD_Y64 * MAX_T, C_SIZE_T))
          call c_f_pointer(dst_yptr64, dst_ycol64, [LD_Y64, MAX_T])
          dst_ycol64 = 0.0_dp
          plan_y64 = fftw_plan_r2r_1d(int(MY, C_INT), dst_ycol64(:, 1), dst_ycol64(:, 1), &
              FFTW_RODFT00, FFTW_MEASURE)
        end if
      else
        dst_ptr32 = fftwf_alloc_real(int(LD_DST * MY, C_SIZE_T))
        call c_f_pointer(dst_ptr32, dst_buf32, [LD_DST, MY])
        dst_buf32 = 0.0_sp
        do t = 1, nt
          howmany_t = int(j1_e(t) - j1_s(t) + 1, C_INT)
          plan_x32(t) = fftwf_plan_many_r2r(1_C_INT, n_arr, howmany_t, &
              dst_buf32(:, j1_s(t):j1_e(t)), embed_arr, 1_C_INT, int(LD_DST, C_INT), &
              dst_buf32(:, j1_s(t):j1_e(t)), embed_arr, 1_C_INT, int(LD_DST, C_INT), &
              kind_arr, FFTW_MEASURE)
        end do
        if (solver_id == SOLVER_DST2D) then
          dst_yptr32 = fftwf_alloc_real(int(LD_Y32 * MAX_T, C_SIZE_T))
          call c_f_pointer(dst_yptr32, dst_ycol32, [LD_Y32, MAX_T])
          dst_ycol32 = 0.0_sp
          plan_y32 = fftwf_plan_r2r_1d(int(MY, C_INT), dst_ycol32(:, 1), dst_ycol32(:, 1), &
              FFTW_RODFT00, FFTW_MEASURE)
        end if
      end if
      t1 = wall_seconds()
      plan_time_ms = (t1 - t0) * 1000.0_dp
    end select
  end subroutine init_solver_resources

  subroutine destroy_solver_resources()
    integer :: t
    do t = 1, MAX_T
      if (c_associated(plan_x64(t))) call fftw_destroy_plan(plan_x64(t))
      if (c_associated(plan_x32(t))) call fftwf_destroy_plan(plan_x32(t))
    end do
    if (c_associated(plan_y64)) call fftw_destroy_plan(plan_y64)
    if (c_associated(plan_y32)) call fftwf_destroy_plan(plan_y32)
    if (c_associated(dst_ptr64))  call fftw_free(dst_ptr64)
    if (c_associated(dst_ptr32))  call fftw_free(dst_ptr32)
    if (c_associated(dst_yptr64)) call fftw_free(dst_yptr64)
    if (c_associated(dst_yptr32)) call fftw_free(dst_yptr32)
  end subroutine destroy_solver_resources

  subroutine init_flow_state(flux_flag)
    integer, intent(in) :: flux_flag
    integer :: i, j

    if (flux_flag == 0) then
      do j = 1, MYM
        do i = 1, NXM
          v_field(i, j)    = -(y_grid(j) - 1.0_dp) * inv_DM(i, j)
          Psi(i, j)        = (x_grid(i) + A_CIRC) * (y_grid(j) - 1.0_dp)
          Omega_ab(i, j, 0) = 0.0_dp
        end do
      end do
      do i = 1, NXM
        u_field(i, 1) = 0.0_dp
      end do
      do j = 2, MYM
        do i = 1, NXM
          u_field(i, j) = (x_grid(i) + A_CIRC) * inv_DM(i, j)
        end do
      end do
    else
      do j = 1, MYM
        do i = 1, NXM
          v_field(i, j)    = -(y_grid(j) - 1.0_dp)
          Psi(i, j)        = (x_grid(i) + A_CIRC) * (y_grid(j) - 1.0_dp)
          Omega_ab(i, j, 0) = 0.0_dp
        end do
      end do
      do i = 1, NXM
        u_field(i, 1) = 0.0_dp
      end do
      do j = 2, MYM
        do i = 1, NXM
          u_field(i, j) = x_grid(i) + A_CIRC
        end do
      end do
    end if

    do i = 1, NXM
      Omega_ab(i, 1, 0) = (7.0_dp * Psi(i, 1) - 8.0_dp * Psi(i, 2) + Psi(i, 3)) * inv_2dyy * inv_DM2(i, 1)
    end do
  end subroutine init_flow_state

  real(dp) function poisson_residual_inf_64(Om, Ps) result(rmax)
    real(dp), intent(in) :: Om(NXM, MYM), Ps(NXM, MYM)
    integer :: i, j
    real(dp) :: r
    rmax = 0.0_dp
    do j = 2, MY + 1
      do i = 2, NX + 1
        r = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
            + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
        rmax = max(rmax, abs(r))
      end do
    end do
  end function poisson_residual_inf_64

  ! =====================================================================
  ! Per-thread step kernels (invoked inside hoisted !$omp parallel)
  ! =====================================================================
  subroutine omega_slice_std(js, je, Om_in, Om_out, u, v)
    integer,  intent(in)  :: js, je
    real(dp), intent(in)  :: Om_in(NXM, MYM), u(NXM, MYM), v(NXM, MYM)
    real(dp), intent(out) :: Om_out(NXM, MYM)
    integer :: i, j
    do j = js, je
      do i = 2, NX + 1
        Om_out(i, j) = Om_in(i, j) * c_diag(i, j) + inv_DM2(i, j) * ( &
            Om_in(i+1, j) * (-cx2 * u(i+1, j) * DM(i+1, j) + alphaX) + &
            Om_in(i-1, j) * ( cx2 * u(i-1, j) * DM(i-1, j) + alphaX) + &
            Om_in(i, j+1) * (-cy2 * v(i, j+1) * DM(i, j+1) + alphaY) + &
            Om_in(i, j-1) * ( cy2 * v(i, j-1) * DM(i, j-1) + alphaY) )
      end do
    end do
  end subroutine omega_slice_std

  subroutine omega_slice_flux(js, je, Om_in, Om_out, uhat, vhat)
    integer,  intent(in)  :: js, je
    real(dp), intent(in)  :: Om_in(NXM, MYM), uhat(NXM, MYM), vhat(NXM, MYM)
    real(dp), intent(out) :: Om_out(NXM, MYM)
    integer :: i, j
    do j = js, je
      do i = 2, NX + 1
        Om_out(i, j) = Om_in(i, j) * c_diag(i, j) + inv_DM2(i, j) * ( &
            Om_in(i+1, j) * (-cx2 * uhat(i+1, j) + alphaX) + &
            Om_in(i-1, j) * ( cx2 * uhat(i-1, j) + alphaX) + &
            Om_in(i, j+1) * (-cy2 * vhat(i, j+1) + alphaY) + &
            Om_in(i, j-1) * ( cy2 * vhat(i, j-1) + alphaY) )
      end do
    end do
  end subroutine omega_slice_flux

  subroutine extrap_slice(step, js, je, Ps, Ps_prev)
    integer,  intent(in)    :: step, js, je
    real(dp), intent(inout) :: Ps(NXM, MYM), Ps_prev(NXM, MYM)
    integer :: i, j
    real(dp) :: cur
    if (step == 1) then
      do j = js, je
        do i = 2, NX + 1
          Ps_prev(i, j) = Ps(i, j)
        end do
      end do
    else
      do j = js, je
        do i = 2, NX + 1
          cur = Ps(i, j)
          Ps(i, j) = 2.0_dp * cur - Ps_prev(i, j)
          Ps_prev(i, j) = cur
        end do
      end do
    end if
  end subroutine extrap_slice

  subroutine apply_bcs_std_serial(step, Om, Ps, u, v)
    integer,  intent(in)    :: step
    real(dp), intent(inout) :: Om(NXM, MYM), Ps(NXM, MYM), u(NXM, MYM), v(NXM, MYM)
    integer :: i, j
    real(dp) :: t, f, jet_v

    t = real(step, dp) * DT_VAL
    f = sin(2.0_dp * FORTRAN_PI * FREQ_JET * t)
    jet_v = C0_JET * f

    ! Lower & Upper BCs (ordered in i for exact jet stencil semantics!)
    do i = 1, NXM
      Ps(i, 1) = jet_psi_coeff(i) * f
      Om(i, 1) = (7.0_dp * Ps(i, 1) - 8.0_dp * Ps(i, 2) + Ps(i, 3)) * inv_2dyy * inv_DM2(i, 1)
      u(i, 1) = 0.0_dp
      if (i > IA_JET .and. i < IB_JET) then
        v(i, 1) = jet_v
      else
        v(i, 1) = 0.0_dp
      end if
      if (i >= IA_JET - 1 .and. i <= IB_JET + 1) then
        Om(i, 1) = Om(i, 1) + (v(i+1, 1) * jet_dm1(i+1) - v(i-1, 1) * jet_dm1(i-1)) * inv_dx2 * inv_DM2(i, 1)
      end if

      Om(i, MYM) = 0.0_dp
      Ps(i, MYM) = top_psi(i)
      u(i, MYM)  = top_u(i)
      v(i, MYM)  = top_v(i)
    end do

    ! Side BCs (MUST execute BEFORE interior velocity update!)
    do j = 2, IBL
      Om(1, j)   = Om(2, j);      Ps(1, j)   = Ps(2, j)
      u(1, j)    = u(2, j);       v(1, j)    = v(2, j)
      Om(NXM, j) = Om(NX + 1, j); Ps(NXM, j) = Ps(NX + 1, j)
      u(NXM, j)  = u(NX + 1, j);  v(NXM, j)  = v(NX + 1, j)
    end do
    do j = IBL + 1, MY + 1
      Om(1, j)   = 0.0_dp;        Ps(1, j)   = left_psi(j)
      u(1, j)    = left_u(j);     v(1, j)    = left_v(j)
      Om(NXM, j) = 0.0_dp;        Ps(NXM, j) = right_psi(j)
      u(NXM, j)  = right_u(j);    v(NXM, j)  = right_v(j)
    end do
  end subroutine apply_bcs_std_serial

  subroutine apply_bcs_flux_serial(step, Om, Ps, uhat, vhat)
    integer,  intent(in)    :: step
    real(dp), intent(inout) :: Om(NXM, MYM), Ps(NXM, MYM), uhat(NXM, MYM), vhat(NXM, MYM)
    integer :: i, j
    real(dp) :: t, f, jet_v

    t = real(step, dp) * DT_VAL
    f = sin(2.0_dp * FORTRAN_PI * FREQ_JET * t)
    jet_v = C0_JET * f

    do i = 1, NXM
      Ps(i, 1) = jet_psi_coeff(i) * f
      Om(i, 1) = (7.0_dp * Ps(i, 1) - 8.0_dp * Ps(i, 2) + Ps(i, 3)) * inv_2dyy * inv_DM2(i, 1)
      uhat(i, 1) = 0.0_dp
      if (i > IA_JET .and. i < IB_JET) then
        vhat(i, 1) = jet_v * jet_dm1(i)
      else
        vhat(i, 1) = 0.0_dp
      end if
      if (i >= IA_JET - 1 .and. i <= IB_JET + 1) then
        Om(i, 1) = Om(i, 1) + (vhat(i+1, 1) - vhat(i-1, 1)) * inv_dx2 * inv_DM2(i, 1)
      end if

      Om(i, MYM)   = 0.0_dp
      Ps(i, MYM)   = top_psi(i)
      uhat(i, MYM) = top_uhat(i)
      vhat(i, MYM) = top_vhat(i)
    end do

    do j = 2, IBL
      Om(1, j)     = Om(2, j);      Ps(1, j)     = Ps(2, j)
      uhat(1, j)   = uhat(2, j) * side_ratio_L(j)
      vhat(1, j)   = vhat(2, j) * side_ratio_L(j)
      Om(NXM, j)   = Om(NX + 1, j); Ps(NXM, j)   = Ps(NX + 1, j)
      uhat(NXM, j) = uhat(NX + 1, j) * side_ratio_R(j)
      vhat(NXM, j) = vhat(NX + 1, j) * side_ratio_R(j)
    end do
    do j = IBL + 1, MY + 1
      Om(1, j)     = 0.0_dp;        Ps(1, j)     = left_psi(j)
      uhat(1, j)   = left_uhat(j);  vhat(1, j)   = left_vhat(j)
      Om(NXM, j)   = 0.0_dp;        Ps(NXM, j)   = right_psi(j)
      uhat(NXM, j) = right_uhat(j); vhat(NXM, j) = right_vhat(j)
    end do
  end subroutine apply_bcs_flux_serial

  ! =====================================================================
  ! SOLVER 1: JACOBI (Hoisted Parallel + Spin-Barrier, FP64 & Mixed FP32)
  ! =====================================================================
  subroutine solve_jacobi_64_par(tid, nt, lsense, Om, Ps, iters)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: iters
    integer(C_INT) :: nt_c
    integer :: js, je, i, j, cur, t
    real(dp) :: loc_diff, g_diff, val
    integer, parameter :: MAX_IT = 500000

    nt_c = int(nt, C_INT)
    js = jy_s(tid); je = jy_e(tid)

    if (tid == 1) then
      jac_buf(:, 1)   = Ps(:, 1)
      jac_buf(:, MYM) = Ps(:, MYM)
    end if
    do j = js, je
      jac_buf(1, j)   = Ps(1, j)
      jac_buf(NXM, j) = Ps(NXM, j)
      do i = 2, NX + 1
        rhs64(i, j) = dxx_DM2(i, j) * Om(i, j)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    cur = 0
    iters = 0
    do
      loc_diff = 0.0_dp
      if (cur == 0) then
        do j = js, je
          do i = 2, NX + 1
            val = kappaA * (rhs64(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                  + kappa2 * (Ps(i, j+1) + Ps(i, j-1)))
            jac_buf(i, j) = val
            loc_diff = max(loc_diff, abs(val - Ps(i, j)))
          end do
        end do
      else
        do j = js, je
          do i = 2, NX + 1
            val = kappaA * (rhs64(i, j) + jac_buf(i+1, j) + jac_buf(i-1, j) &
                  + kappa2 * (jac_buf(i, j+1) + jac_buf(i, j-1)))
            Ps(i, j) = val
            loc_diff = max(loc_diff, abs(val - jac_buf(i, j)))
          end do
        end do
      end if

      tred64(1, tid, cur) = loc_diff
      call spin_barrier_wait(nt_c, lsense)

      g_diff = tred64(1, 1, cur)
      do t = 2, nt
        g_diff = max(g_diff, tred64(1, t, cur))
      end do
      iters = iters + 1
      cur = 1 - cur
      if (g_diff <= TOL_VAL .or. iters >= MAX_IT) exit
    end do

    if (cur == 1) then
      do j = js, je
        do i = 2, NX + 1
          Ps(i, j) = jac_buf(i, j)
        end do
      end do
      call spin_barrier_wait(nt_c, lsense)
    end if
  end subroutine solve_jacobi_64_par

  subroutine solve_jacobi_32_par(tid, nt, lsense, Om, Ps, iters)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: iters
    integer(C_INT) :: nt_c
    integer :: js, je, i, j, cur, t
    real(dp) :: r64
    real(sp) :: loc_diff, g_diff, val, tol_sp
    integer, parameter :: MAX_IT = 500000

    nt_c = int(nt, C_INT)
    js = jy_s(tid); je = jy_e(tid)
    tol_sp = real(TOL_VAL, sp)

    if (tid == 1) then
      diag_refinement_passes_total = diag_refinement_passes_total + 1
      jac_d32(:, 1, 0)   = 0.0_sp; jac_d32(:, MYM, 0) = 0.0_sp
      jac_d32(:, 1, 1)   = 0.0_sp; jac_d32(:, MYM, 1) = 0.0_sp
    end if
    do j = js, je
      jac_d32(1, j, 0) = 0.0_sp; jac_d32(NXM, j, 0) = 0.0_sp
      jac_d32(1, j, 1) = 0.0_sp; jac_d32(NXM, j, 1) = 0.0_sp
      do i = 2, NX + 1
        r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
              + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
        rhs32(i, j) = real(r64, sp)
        jac_d32(i, j, 0) = 0.0_sp
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    cur = 0
    iters = 0
    do
      loc_diff = 0.0_sp
      if (cur == 0) then
        do j = js, je
          do i = 2, NX + 1
            val = kappaA_sp * (rhs32(i, j) + jac_d32(i+1, j, 0) + jac_d32(i-1, j, 0) &
                  + kappa2_sp * (jac_d32(i, j+1, 0) + jac_d32(i, j-1, 0)))
            jac_d32(i, j, 1) = val
            loc_diff = max(loc_diff, abs(val - jac_d32(i, j, 0)))
          end do
        end do
      else
        do j = js, je
          do i = 2, NX + 1
            val = kappaA_sp * (rhs32(i, j) + jac_d32(i+1, j, 1) + jac_d32(i-1, j, 1) &
                  + kappa2_sp * (jac_d32(i, j+1, 1) + jac_d32(i, j-1, 1)))
            jac_d32(i, j, 0) = val
            loc_diff = max(loc_diff, abs(val - jac_d32(i, j, 1)))
          end do
        end do
      end if

      tred32(1, tid, cur) = loc_diff
      call spin_barrier_wait(nt_c, lsense)

      g_diff = tred32(1, 1, cur)
      do t = 2, nt
        g_diff = max(g_diff, tred32(1, t, cur))
      end do
      iters = iters + 1
      cur = 1 - cur
      if (g_diff <= tol_sp .or. iters >= MAX_IT) exit
    end do

    do j = js, je
      do i = 2, NX + 1
        Ps(i, j) = Ps(i, j) + real(jac_d32(i, j, cur), dp)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_jacobi_32_par

  ! =====================================================================
  ! SOLVER 2: PACKED RED-BLACK SOR (Hoisted Parallel + Spin-Barrier)
  ! Delta formulation in FP64 (homogeneous zero BCs -> eliminates Psi~215 ULP noise!)
  ! =====================================================================
  subroutine solve_rbsor_64_par(tid, nt, lsense, Om, Ps, iters)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: iters
    integer(C_INT) :: nt_c
    integer :: js, je, i, j, k, it, t, bslot
    real(dp) :: w_sor, w1_sor, c_om, loc_res, g_res, rval
    integer, parameter :: CHECK_EVERY = 8, MAX_IT = 50000

    nt_c = int(nt, C_INT)
    js = jy_s(tid); je = jy_e(tid)
    w_sor  = omega_rbsor
    w1_sor = 1.0_dp - w_sor
    c_om   = w_sor * kappaA

    if (tid == 1) then
      rb_R64(:, 1)   = 0.0_dp; rb_R64(:, MYM) = 0.0_dp
      rb_B64(:, 1)   = 0.0_dp; rb_B64(:, MYM) = 0.0_dp
    end if
    loc_res = 0.0_dp
    do j = js, je
      rb_R64(0:NRB, j) = 0.0_dp
      rb_B64(0:NRB, j) = 0.0_dp
      if (iand(j, 1) == 0) then
        do k = 1, 100
          i = 2 * k
          rval = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                 + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
          loc_res = max(loc_res, abs(rval))
          rb_sR64(k, j) = rval
        end do
        do k = 1, 99
          i = 2 * k + 1
          rval = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                 + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
          loc_res = max(loc_res, abs(rval))
          rb_sB64(k, j) = rval
        end do
      else
        do k = 1, 99
          i = 2 * k + 1
          rval = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                 + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
          loc_res = max(loc_res, abs(rval))
          rb_sR64(k, j) = rval
        end do
        do k = 1, 100
          i = 2 * k
          rval = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                 + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
          loc_res = max(loc_res, abs(rval))
          rb_sB64(k, j) = rval
        end do
      end if
    end do

    bslot = 0
    tred64(1, tid, bslot) = loc_res
    call spin_barrier_wait(nt_c, lsense)
    g_res = tred64(1, 1, bslot)
    do t = 2, nt
      g_res = max(g_res, tred64(1, t, bslot))
    end do
    bslot = 1 - bslot

    iters = 0
    if (g_res <= TOL_VAL) return

    do
      do it = 1, CHECK_EVERY
        ! Red sweep
        do j = js, je
          if (iand(j, 1) == 0) then
            do k = 1, 100
              rb_R64(k, j) = w1_sor * rb_R64(k, j) + c_om * (rb_sR64(k, j) &
                  + rb_B64(k-1, j) + rb_B64(k, j) + kappa2 * (rb_B64(k, j-1) + rb_B64(k, j+1)))
            end do
          else
            do k = 1, 99
              rb_R64(k, j) = w1_sor * rb_R64(k, j) + c_om * (rb_sR64(k, j) &
                  + rb_B64(k, j) + rb_B64(k+1, j) + kappa2 * (rb_B64(k, j-1) + rb_B64(k, j+1)))
            end do
          end if
        end do
        call spin_barrier_wait(nt_c, lsense)

        ! Black sweep
        do j = js, je
          if (iand(j, 1) == 0) then
            do k = 1, 99
              rb_B64(k, j) = w1_sor * rb_B64(k, j) + c_om * (rb_sB64(k, j) &
                  + rb_R64(k, j) + rb_R64(k+1, j) + kappa2 * (rb_R64(k, j-1) + rb_R64(k, j+1)))
            end do
          else
            do k = 1, 100
              rb_B64(k, j) = w1_sor * rb_B64(k, j) + c_om * (rb_sB64(k, j) &
                  + rb_R64(k-1, j) + rb_R64(k, j) + kappa2 * (rb_R64(k, j-1) + rb_R64(k, j+1)))
            end do
          end if
        end do
        call spin_barrier_wait(nt_c, lsense)
      end do

      iters = iters + CHECK_EVERY
      loc_res = 0.0_dp
      do j = js, je
        if (iand(j, 1) == 0) then
          do k = 1, 100
            rval = rb_sR64(k, j) + rb_B64(k-1, j) + rb_B64(k, j) &
                   + kappa2 * (rb_B64(k, j-1) + rb_B64(k, j+1)) - diag_coeff * rb_R64(k, j)
            loc_res = max(loc_res, abs(rval))
          end do
          do k = 1, 99
            rval = rb_sB64(k, j) + rb_R64(k, j) + rb_R64(k+1, j) &
                   + kappa2 * (rb_R64(k, j-1) + rb_R64(k, j+1)) - diag_coeff * rb_B64(k, j)
            loc_res = max(loc_res, abs(rval))
          end do
        else
          do k = 1, 99
            rval = rb_sR64(k, j) + rb_B64(k, j) + rb_B64(k+1, j) &
                   + kappa2 * (rb_B64(k, j-1) + rb_B64(k, j+1)) - diag_coeff * rb_R64(k, j)
            loc_res = max(loc_res, abs(rval))
          end do
          do k = 1, 100
            rval = rb_sB64(k, j) + rb_R64(k-1, j) + rb_R64(k, j) &
                   + kappa2 * (rb_R64(k, j-1) + rb_R64(k, j+1)) - diag_coeff * rb_B64(k, j)
            loc_res = max(loc_res, abs(rval))
          end do
        end if
      end do

      tred64(1, tid, bslot) = loc_res
      call spin_barrier_wait(nt_c, lsense)
      g_res = tred64(1, 1, bslot)
      do t = 2, nt
        g_res = max(g_res, tred64(1, t, bslot))
      end do
      bslot = 1 - bslot
      if (g_res <= TOL_VAL .or. iters >= MAX_IT) exit
    end do

    ! Accumulate delta64 into Ps
    do j = js, je
      if (iand(j, 1) == 0) then
        do k = 1, 100
          Ps(2*k, j) = Ps(2*k, j) + rb_R64(k, j)
        end do
        do k = 1, 99
          Ps(2*k + 1, j) = Ps(2*k + 1, j) + rb_B64(k, j)
        end do
      else
        do k = 1, 99
          Ps(2*k + 1, j) = Ps(2*k + 1, j) + rb_R64(k, j)
        end do
        do k = 1, 100
          Ps(2*k, j) = Ps(2*k, j) + rb_B64(k, j)
        end do
      end if
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_rbsor_64_par

  subroutine solve_rbsor_32_par(tid, nt, lsense, Om, Ps, iters)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: iters
    integer(C_INT) :: nt_c
    integer :: js, je, i, j, k, it, t, pass, bslot
    real(dp) :: r64, loc_r64, r_inf
    real(sp) :: w_sor, w1_sor, c_om, loc_res, g_res, rval, tol_sp
    integer, parameter :: CHECK_EVERY = 8, MAX_IT = 50000

    nt_c = int(nt, C_INT)
    js = jy_s(tid); je = jy_e(tid)
    w_sor  = omega_rbsor_sp
    w1_sor = 1.0_sp - w_sor
    c_om   = w_sor * kappaA_sp
    iters  = 0
    bslot  = 0

    do pass = 1, 3
      loc_r64 = 0.0_dp
      if (tid == 1) then
        rb_R32(:, 1)   = 0.0_sp; rb_R32(:, MYM) = 0.0_sp
        rb_B32(:, 1)   = 0.0_sp; rb_B32(:, MYM) = 0.0_sp
      end if
      do j = js, je
        rb_R32(0:NRB, j) = 0.0_sp
        rb_B32(0:NRB, j) = 0.0_sp
        if (iand(j, 1) == 0) then
          do k = 1, 100
            i = 2 * k
            r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                  + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
            loc_r64 = max(loc_r64, abs(r64))
            rb_sR32(k, j) = real(r64, sp)
          end do
          do k = 1, 99
            i = 2 * k + 1
            r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                  + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
            loc_r64 = max(loc_r64, abs(r64))
            rb_sB32(k, j) = real(r64, sp)
          end do
        else
          do k = 1, 99
            i = 2 * k + 1
            r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                  + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
            loc_r64 = max(loc_r64, abs(r64))
            rb_sR32(k, j) = real(r64, sp)
          end do
          do k = 1, 100
            i = 2 * k
            r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                  + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
            loc_r64 = max(loc_r64, abs(r64))
            rb_sB32(k, j) = real(r64, sp)
          end do
        end if
      end do

      tred64(1, tid, bslot) = loc_r64
      call spin_barrier_wait(nt_c, lsense)
      r_inf = tred64(1, 1, bslot)
      do t = 2, nt
        r_inf = max(r_inf, tred64(1, t, bslot))
      end do
      bslot = 1 - bslot
      if (r_inf <= TOL_VAL) exit

      if (tid == 1) diag_refinement_passes_total = diag_refinement_passes_total + 1
      tol_sp = max(0.8_sp * real(TOL_VAL, sp), 1.0e-5_sp * real(r_inf, sp))

      do
        do it = 1, CHECK_EVERY
          do j = js, je
            if (iand(j, 1) == 0) then
              do k = 1, 100
                rb_R32(k, j) = w1_sor * rb_R32(k, j) + c_om * (rb_sR32(k, j) &
                    + rb_B32(k-1, j) + rb_B32(k, j) + kappa2_sp * (rb_B32(k, j-1) + rb_B32(k, j+1)))
              end do
            else
              do k = 1, 99
                rb_R32(k, j) = w1_sor * rb_R32(k, j) + c_om * (rb_sR32(k, j) &
                    + rb_B32(k, j) + rb_B32(k+1, j) + kappa2_sp * (rb_B32(k, j-1) + rb_B32(k, j+1)))
              end do
            end if
          end do
          call spin_barrier_wait(nt_c, lsense)

          do j = js, je
            if (iand(j, 1) == 0) then
              do k = 1, 99
                rb_B32(k, j) = w1_sor * rb_B32(k, j) + c_om * (rb_sB32(k, j) &
                    + rb_R32(k, j) + rb_R32(k+1, j) + kappa2_sp * (rb_R32(k, j-1) + rb_R32(k, j+1)))
              end do
            else
              do k = 1, 100
                rb_B32(k, j) = w1_sor * rb_B32(k, j) + c_om * (rb_sB32(k, j) &
                    + rb_R32(k-1, j) + rb_R32(k, j) + kappa2_sp * (rb_R32(k, j-1) + rb_R32(k, j+1)))
              end do
            end if
          end do
          call spin_barrier_wait(nt_c, lsense)
        end do

        iters = iters + CHECK_EVERY
        loc_res = 0.0_sp
        do j = js, je
          if (iand(j, 1) == 0) then
            do k = 1, 100
              rval = rb_sR32(k, j) + rb_B32(k-1, j) + rb_B32(k, j) &
                     + kappa2_sp * (rb_B32(k, j-1) + rb_B32(k, j+1)) - diag_coeff_sp * rb_R32(k, j)
              loc_res = max(loc_res, abs(rval))
            end do
            do k = 1, 99
              rval = rb_sB32(k, j) + rb_R32(k, j) + rb_R32(k+1, j) &
                     + kappa2_sp * (rb_R32(k, j-1) + rb_R32(k, j+1)) - diag_coeff_sp * rb_B32(k, j)
              loc_res = max(loc_res, abs(rval))
            end do
          else
            do k = 1, 99
              rval = rb_sR32(k, j) + rb_B32(k, j) + rb_B32(k+1, j) &
                     + kappa2_sp * (rb_B32(k, j-1) + rb_B32(k, j+1)) - diag_coeff_sp * rb_R32(k, j)
              loc_res = max(loc_res, abs(rval))
            end do
            do k = 1, 100
              rval = rb_sB32(k, j) + rb_R32(k-1, j) + rb_R32(k, j) &
                     + kappa2_sp * (rb_R32(k, j-1) + rb_R32(k, j+1)) - diag_coeff_sp * rb_B32(k, j)
              loc_res = max(loc_res, abs(rval))
            end do
          end if
        end do

        tred32(1, tid, bslot) = loc_res
        call spin_barrier_wait(nt_c, lsense)
        g_res = tred32(1, 1, bslot)
        do t = 2, nt
          g_res = max(g_res, tred32(1, t, bslot))
        end do
        bslot = 1 - bslot
        if (g_res <= tol_sp .or. iters >= MAX_IT) exit
      end do

      ! Accumulate delta32 into FP64 Ps
      do j = js, je
        if (iand(j, 1) == 0) then
          do k = 1, 100
            Ps(2*k, j) = Ps(2*k, j) + real(rb_R32(k, j), dp)
          end do
          do k = 1, 99
            Ps(2*k + 1, j) = Ps(2*k + 1, j) + real(rb_B32(k, j), dp)
          end do
        else
          do k = 1, 99
            Ps(2*k + 1, j) = Ps(2*k + 1, j) + real(rb_R32(k, j), dp)
          end do
          do k = 1, 100
            Ps(2*k, j) = Ps(2*k, j) + real(rb_B32(k, j), dp)
          end do
        end if
      end do
      call spin_barrier_wait(nt_c, lsense)
      if (tol_sp <= 0.85_sp * real(TOL_VAL, sp)) exit
    end do
  end subroutine solve_rbsor_32_par

  ! =====================================================================
  ! SOLVER 3: RED-BLACK (ODD/EVEN i) Y-LINE SOR (Parallel Column-Sliced!)
  ! Each thread keeps its own L1-resident Thomas scratch!
  ! =====================================================================
  subroutine solve_linesor_64_par(tid, nt, lsense, Om, Ps, iters)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: iters
    integer(C_INT) :: nt_c
    integer :: js, je, kes, kee, kos, koe, j, k, it, t, bslot, kk
    real(dp) :: w_sor, w1_sor, id, val, loc_res, g_res, rval
    real(dp) :: t_loc(max(1, max(ke_ls_e(tid) - ke_ls_s(tid) + 1, ko_ls_e(tid) - ko_ls_s(tid) + 1)), MYM)
    integer, parameter :: CHECK_EVERY = 4, MAX_IT = 20000

    nt_c = int(nt, C_INT)
    js  = jy_s(tid);    je  = jy_e(tid)
    kes = ke_ls_s(tid); kee = ke_ls_e(tid)
    kos = ko_ls_s(tid); koe = ko_ls_e(tid)
    w_sor  = omega_linesor
    w1_sor = 1.0_dp - w_sor

    if (tid == 1) then
      do k = 1, 100
        ls_Pe64(k, 1)   = Ps(2*k, 1)
        ls_Pe64(k, MYM) = Ps(2*k, MYM)
      end do
      do k = 0, 100
        ls_Po64(k, 1)   = Ps(2*k + 1, 1)
        ls_Po64(k, MYM) = Ps(2*k + 1, MYM)
      end do
    end if
    do j = js, je
      ls_Po64(0, j)   = Ps(1, j)
      ls_Po64(100, j) = Ps(NXM, j)
      do k = 1, 100
        ls_Pe64(k, j) = Ps(2*k, j)
        ls_se64(k, j) = dxx_DM2(2*k, j) * Om(2*k, j)
      end do
      do k = 1, 99
        ls_Po64(k, j) = Ps(2*k + 1, j)
        ls_so64(k, j) = dxx_DM2(2*k + 1, j) * Om(2*k + 1, j)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    iters = 0
    bslot = 0
    do
      do it = 1, CHECK_EVERY
        ! RED PASS: Even i columns (k = kes..kee)
        id = inv_d_line64(1)
        do k = kes, kee
          kk = k - kes + 1
          t_loc(kk, 2) = (inv_kappa2 * (ls_se64(k, 2) + ls_Po64(k-1, 2) + ls_Po64(k, 2)) + ls_Pe64(k, 1)) * id
        end do
        do j = 3, MY
          id = inv_d_line64(j - 1)
          do k = kes, kee
            kk = k - kes + 1
            t_loc(kk, j) = (inv_kappa2 * (ls_se64(k, j) + ls_Po64(k-1, j) + ls_Po64(k, j)) + t_loc(kk, j-1)) * id
          end do
        end do
        id = inv_d_line64(MY)
        do k = kes, kee
          kk = k - kes + 1
          val = (inv_kappa2 * (ls_se64(k, MY+1) + ls_Po64(k-1, MY+1) + ls_Po64(k, MY+1)) &
                 + ls_Pe64(k, MYM) + t_loc(kk, MY)) * id
          t_loc(kk, MY+1) = val
          ls_Pe64(k, MY+1) = w1_sor * ls_Pe64(k, MY+1) + w_sor * val
        end do
        do j = MY, 2, -1
          id = inv_d_line64(j - 1)
          do k = kes, kee
            kk = k - kes + 1
            val = t_loc(kk, j) + id * t_loc(kk, j+1)
            t_loc(kk, j) = val
            ls_Pe64(k, j) = w1_sor * ls_Pe64(k, j) + w_sor * val
          end do
        end do
        call spin_barrier_wait(nt_c, lsense)

        ! BLACK PASS: Odd i columns (k = kos..koe)
        id = inv_d_line64(1)
        do k = kos, koe
          kk = k - kos + 1
          t_loc(kk, 2) = (inv_kappa2 * (ls_so64(k, 2) + ls_Pe64(k, 2) + ls_Pe64(k+1, 2)) + ls_Po64(k, 1)) * id
        end do
        do j = 3, MY
          id = inv_d_line64(j - 1)
          do k = kos, koe
            kk = k - kos + 1
            t_loc(kk, j) = (inv_kappa2 * (ls_so64(k, j) + ls_Pe64(k, j) + ls_Pe64(k+1, j)) + t_loc(kk, j-1)) * id
          end do
        end do
        id = inv_d_line64(MY)
        do k = kos, koe
          kk = k - kos + 1
          val = (inv_kappa2 * (ls_so64(k, MY+1) + ls_Pe64(k, MY+1) + ls_Pe64(k+1, MY+1)) &
                 + ls_Po64(k, MYM) + t_loc(kk, MY)) * id
          t_loc(kk, MY+1) = val
          ls_Po64(k, MY+1) = w1_sor * ls_Po64(k, MY+1) + w_sor * val
        end do
        do j = MY, 2, -1
          id = inv_d_line64(j - 1)
          do k = kos, koe
            kk = k - kos + 1
            val = t_loc(kk, j) + id * t_loc(kk, j+1)
            t_loc(kk, j) = val
            ls_Po64(k, j) = w1_sor * ls_Po64(k, j) + w_sor * val
          end do
        end do
        call spin_barrier_wait(nt_c, lsense)
      end do

      iters = iters + CHECK_EVERY
      loc_res = 0.0_dp
      do j = js, je
        do k = 1, 100
          rval = ls_se64(k, j) + ls_Po64(k-1, j) + ls_Po64(k, j) &
                 + kappa2 * (ls_Pe64(k, j-1) + ls_Pe64(k, j+1)) - diag_coeff * ls_Pe64(k, j)
          loc_res = max(loc_res, abs(rval))
        end do
        do k = 1, 99
          rval = ls_so64(k, j) + ls_Pe64(k, j) + ls_Pe64(k+1, j) &
                 + kappa2 * (ls_Po64(k, j-1) + ls_Po64(k, j+1)) - diag_coeff * ls_Po64(k, j)
          loc_res = max(loc_res, abs(rval))
        end do
      end do

      tred64(1, tid, bslot) = loc_res
      call spin_barrier_wait(nt_c, lsense)
      g_res = tred64(1, 1, bslot)
      do t = 2, nt
        g_res = max(g_res, tred64(1, t, bslot))
      end do
      bslot = 1 - bslot
      if (g_res <= TOL_VAL .or. iters >= MAX_IT) exit
    end do

    do j = js, je
      do k = 1, 100
        Ps(2*k, j) = ls_Pe64(k, j)
      end do
      do k = 1, 99
        Ps(2*k + 1, j) = ls_Po64(k, j)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_linesor_64_par

  subroutine solve_linesor_32_par(tid, nt, lsense, Om, Ps, iters)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: iters
    integer(C_INT) :: nt_c
    integer :: js, je, kes, kee, kos, koe, i, j, k, kk, it, t, pass, bslot
    real(dp) :: r64, loc_r64, r_inf
    real(sp) :: w_sor, w1_sor, id, val, loc_res, g_res, rval, tol_sp
    real(sp) :: t_loc(max(1, max(ke_ls_e(tid) - ke_ls_s(tid) + 1, ko_ls_e(tid) - ko_ls_s(tid) + 1)), MYM)
    integer, parameter :: CHECK_EVERY = 4, MAX_IT = 20000

    nt_c = int(nt, C_INT)
    js  = jy_s(tid);    je  = jy_e(tid)
    kes = ke_ls_s(tid); kee = ke_ls_e(tid)
    kos = ko_ls_s(tid); koe = ko_ls_e(tid)
    w_sor  = omega_linesor_sp
    w1_sor = 1.0_sp - w_sor
    iters  = 0
    bslot  = 0

    do pass = 1, 3
      loc_r64 = 0.0_dp
      if (tid == 1) then
        ls_Pe32(:, 1)   = 0.0_sp; ls_Pe32(:, MYM) = 0.0_sp
        ls_Po32(:, 1)   = 0.0_sp; ls_Po32(:, MYM) = 0.0_sp
      end if
      do j = js, je
        ls_Pe32(1:100, j) = 0.0_sp
        ls_Po32(0:100, j) = 0.0_sp
        do k = 1, 100
          i = 2 * k
          r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
          loc_r64 = max(loc_r64, abs(r64))
          ls_se32(k, j) = real(r64, sp)
        end do
        do k = 1, 99
          i = 2 * k + 1
          r64 = dxx_DM2(i, j) * Om(i, j) + Ps(i+1, j) + Ps(i-1, j) &
                + kappa2 * (Ps(i, j+1) + Ps(i, j-1)) - diag_coeff * Ps(i, j)
          loc_r64 = max(loc_r64, abs(r64))
          ls_so32(k, j) = real(r64, sp)
        end do
      end do

      tred64(1, tid, bslot) = loc_r64
      call spin_barrier_wait(nt_c, lsense)
      r_inf = tred64(1, 1, bslot)
      do t = 2, nt
        r_inf = max(r_inf, tred64(1, t, bslot))
      end do
      bslot = 1 - bslot
      if (r_inf <= TOL_VAL) exit

      if (tid == 1) diag_refinement_passes_total = diag_refinement_passes_total + 1
      tol_sp = max(0.8_sp * real(TOL_VAL, sp), 1.0e-5_sp * real(r_inf, sp))

      do
        do it = 1, CHECK_EVERY
          id = inv_d_line32(1)
          do k = kes, kee
            kk = k - kes + 1
            t_loc(kk, 2) = inv_kappa2_sp * (ls_se32(k, 2) + ls_Po32(k-1, 2) + ls_Po32(k, 2)) * id
          end do
          do j = 3, MY + 1
            id = inv_d_line32(j - 1)
            do k = kes, kee
              kk = k - kes + 1
              t_loc(kk, j) = (inv_kappa2_sp * (ls_se32(k, j) + ls_Po32(k-1, j) + ls_Po32(k, j)) + t_loc(kk, j-1)) * id
            end do
          end do
          do k = kes, kee
            kk = k - kes + 1
            ls_Pe32(k, MY+1) = w1_sor * ls_Pe32(k, MY+1) + w_sor * t_loc(kk, MY+1)
          end do
          do j = MY, 2, -1
            id = inv_d_line32(j - 1)
            do k = kes, kee
              kk = k - kes + 1
              val = t_loc(kk, j) + id * t_loc(kk, j+1)
              t_loc(kk, j) = val
              ls_Pe32(k, j) = w1_sor * ls_Pe32(k, j) + w_sor * val
            end do
          end do
          call spin_barrier_wait(nt_c, lsense)

          id = inv_d_line32(1)
          do k = kos, koe
            kk = k - kos + 1
            t_loc(kk, 2) = inv_kappa2_sp * (ls_so32(k, 2) + ls_Pe32(k, 2) + ls_Pe32(k+1, 2)) * id
          end do
          do j = 3, MY + 1
            id = inv_d_line32(j - 1)
            do k = kos, koe
              kk = k - kos + 1
              t_loc(kk, j) = (inv_kappa2_sp * (ls_so32(k, j) + ls_Pe32(k, j) + ls_Pe32(k+1, j)) + t_loc(kk, j-1)) * id
            end do
          end do
          do k = kos, koe
            kk = k - kos + 1
            ls_Po32(k, MY+1) = w1_sor * ls_Po32(k, MY+1) + w_sor * t_loc(kk, MY+1)
          end do
          do j = MY, 2, -1
            id = inv_d_line32(j - 1)
            do k = kos, koe
              kk = k - kos + 1
              val = t_loc(kk, j) + id * t_loc(kk, j+1)
              t_loc(kk, j) = val
              ls_Po32(k, j) = w1_sor * ls_Po32(k, j) + w_sor * val
            end do
          end do
          call spin_barrier_wait(nt_c, lsense)
        end do

        iters = iters + CHECK_EVERY
        loc_res = 0.0_sp
        do j = js, je
          do k = 1, 100
            rval = ls_se32(k, j) + ls_Po32(k-1, j) + ls_Po32(k, j) &
                   + kappa2_sp * (ls_Pe32(k, j-1) + ls_Pe32(k, j+1)) - diag_coeff_sp * ls_Pe32(k, j)
            loc_res = max(loc_res, abs(rval))
          end do
          do k = 1, 99
            rval = ls_so32(k, j) + ls_Pe32(k, j) + ls_Pe32(k+1, j) &
                   + kappa2_sp * (ls_Po32(k, j-1) + ls_Po32(k, j+1)) - diag_coeff_sp * ls_Po32(k, j)
            loc_res = max(loc_res, abs(rval))
          end do
        end do

        tred32(1, tid, bslot) = loc_res
        call spin_barrier_wait(nt_c, lsense)
        g_res = tred32(1, 1, bslot)
        do t = 2, nt
          g_res = max(g_res, tred32(1, t, bslot))
        end do
        bslot = 1 - bslot
        if (g_res <= tol_sp .or. iters >= MAX_IT) exit
      end do

      do j = js, je
        do k = 1, 100
          Ps(2*k, j) = Ps(2*k, j) + real(ls_Pe32(k, j), dp)
        end do
        do k = 1, 99
          Ps(2*k + 1, j) = Ps(2*k + 1, j) + real(ls_Po32(k, j), dp)
        end do
      end do
      call spin_barrier_wait(nt_c, lsense)
      if (tol_sp <= 0.85_sp * real(TOL_VAL, sp)) exit
    end do
  end subroutine solve_linesor_32_par

  ! =====================================================================
  ! SOLVER 4: PARALLEL GEOMETRIC MULTIGRID V(1,1) WITH Y-LINE ZEBRA
  ! L0 (199x399) and L1 (99x199) run in parallel across all threads;
  ! L2 (49x99) and L3 (24x49 exact DST+Thomas) run on tid==1 (~12 us).
  ! =====================================================================
  subroutine mg_zebra_even_slice_64(ks, ke, LD, M, ue, uo, fe, zero_uo)
    integer,  intent(in)    :: ks, ke, LD, M
    real(dp), intent(inout) :: ue(0:LD-1, 0:M+1)
    real(dp), intent(in)    :: uo(1:LD, 0:M+1), fe(1:LD, 1:M)
    logical,  intent(in)    :: zero_uo
    integer :: j, k
    real(dp) :: id
    if (ks > ke) return
    if (zero_uo) then
      id = inv_d_line64(1)
      do k = ks, ke
        ue(k, 1) = (inv_kappa2 * fe(k, 1)) * id
      end do
      do j = 2, M
        id = inv_d_line64(j)
        do k = ks, ke
          ue(k, j) = (inv_kappa2 * fe(k, j) + ue(k, j-1)) * id
        end do
      end do
    else
      id = inv_d_line64(1)
      do k = ks, ke
        ue(k, 1) = (inv_kappa2 * (fe(k, 1) + uo(k, 1) + uo(k+1, 1))) * id
      end do
      do j = 2, M
        id = inv_d_line64(j)
        do k = ks, ke
          ue(k, j) = (inv_kappa2 * (fe(k, j) + uo(k, j) + uo(k+1, j)) + ue(k, j-1)) * id
        end do
      end do
    end if
    do j = M - 1, 1, -1
      id = inv_d_line64(j)
      do k = ks, ke
        ue(k, j) = ue(k, j) + id * ue(k, j+1)
      end do
    end do
  end subroutine mg_zebra_even_slice_64

  subroutine mg_zebra_odd_slice_64(ks, ke, LD, M, ue, uo, fo)
    integer,  intent(in)    :: ks, ke, LD, M
    real(dp), intent(in)    :: ue(0:LD-1, 0:M+1), fo(1:LD, 1:M)
    real(dp), intent(inout) :: uo(1:LD, 0:M+1)
    integer :: j, k
    real(dp) :: id
    if (ks > ke) return
    id = inv_d_line64(1)
    do k = ks, ke
      uo(k, 1) = (inv_kappa2 * (fo(k, 1) + ue(k-1, 1) + ue(k, 1))) * id
    end do
    do j = 2, M
      id = inv_d_line64(j)
      do k = ks, ke
        uo(k, j) = (inv_kappa2 * (fo(k, j) + ue(k-1, j) + ue(k, j)) + uo(k, j-1)) * id
      end do
    end do
    do j = M - 1, 1, -1
      id = inv_d_line64(j)
      do k = ks, ke
        uo(k, j) = uo(k, j) + id * uo(k, j+1)
      end do
    end do
  end subroutine mg_zebra_odd_slice_64

  subroutine mg_prolong_slice_64(jcs, jce, Nc, Mc, uc, LD_f, No_f, M_f, ue_f, uo_f)
    integer,  intent(in)    :: jcs, jce, Nc, Mc, LD_f, No_f, M_f
    real(dp), intent(in)    :: uc(0:Nc+1, 0:Mc+1)
    real(dp), intent(inout) :: ue_f(0:LD_f-1, 0:M_f+1), uo_f(1:LD_f, 0:M_f+1)
    integer :: jc, ic, jf
    do jc = jcs, jce
      jf = 2 * jc
      do ic = 1, Nc
        ue_f(ic, jf)   = ue_f(ic, jf)   + uc(ic, jc)
        ue_f(ic, jf-1) = ue_f(ic, jf-1) + 0.5_dp * (uc(ic, jc-1) + uc(ic, jc))
      end do
      do ic = 1, No_f
        uo_f(ic, jf)   = uo_f(ic, jf)   + 0.5_dp * (uc(ic-1, jc) + uc(ic, jc))
        uo_f(ic, jf-1) = uo_f(ic, jf-1) + 0.25_dp * (uc(ic-1, jc-1) + uc(ic, jc-1) + uc(ic-1, jc) + uc(ic, jc))
      end do
    end do
    if (jce == Mc) then
      jf = M_f
      do ic = 1, Nc
        ue_f(ic, jf) = ue_f(ic, jf) + 0.5_dp * uc(ic, Mc)
      end do
      do ic = 1, No_f
        uo_f(ic, jf) = uo_f(ic, jf) + 0.25_dp * (uc(ic-1, Mc) + uc(ic, Mc))
      end do
    end if
  end subroutine mg_prolong_slice_64

  subroutine mg_solve_l2_l3_64()
    integer :: j, k, jc, ic
    real(dp) :: id
    ! Restrict L1 -> L2
    do j = 1, MG_M1
      do k = 1, MG_NE1
        mg_re1_64(k, j) = mg_fe1_64(k, j) + mg_uo1_64(k, j) + mg_uo1_64(k+1, j) &
                          + kappa2 * (mg_ue1_64(k, j-1) + mg_ue1_64(k, j+1)) - diag_coeff * mg_ue1_64(k, j)
      end do
    end do
    do jc = 1, MG_M2
      j = 2 * jc
      do ic = 1, MG_NO2
        k = 2 * ic - 1
        mg_fo2_64(ic, jc) = mg_re1_64(k, j) + 0.5_dp * (mg_re1_64(k, j-1) + mg_re1_64(k, j+1))
      end do
      do ic = 1, MG_NE2
        k = 2 * ic
        mg_fe2_64(ic, jc) = mg_re1_64(k, j) + 0.5_dp * (mg_re1_64(k, j-1) + mg_re1_64(k, j+1))
      end do
    end do

    ! L2 pre-smooth (from 0)
    id = inv_d_line64(1)
    do k = 1, MG_NE2
      mg_ue2_64(k, 1) = (inv_kappa2 * mg_fe2_64(k, 1)) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line64(j)
      do k = 1, MG_NE2
        mg_ue2_64(k, j) = (inv_kappa2 * mg_fe2_64(k, j) + mg_ue2_64(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line64(j)
      do k = 1, MG_NE2
        mg_ue2_64(k, j) = mg_ue2_64(k, j) + id * mg_ue2_64(k, j+1)
      end do
    end do
    id = inv_d_line64(1)
    do k = 1, MG_NO2
      mg_uo2_64(k, 1) = (inv_kappa2 * (mg_fo2_64(k, 1) + mg_ue2_64(k-1, 1) + mg_ue2_64(k, 1))) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line64(j)
      do k = 1, MG_NO2
        mg_uo2_64(k, j) = (inv_kappa2 * (mg_fo2_64(k, j) + mg_ue2_64(k-1, j) + mg_ue2_64(k, j)) + mg_uo2_64(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line64(j)
      do k = 1, MG_NO2
        mg_uo2_64(k, j) = mg_uo2_64(k, j) + id * mg_uo2_64(k, j+1)
      end do
    end do

    ! Restrict L2 -> L3
    do j = 1, MG_M2
      do k = 1, MG_NE2
        mg_re2_64(k, j) = mg_fe2_64(k, j) + mg_uo2_64(k, j) + mg_uo2_64(k+1, j) &
                          + kappa2 * (mg_ue2_64(k, j-1) + mg_ue2_64(k, j+1)) - diag_coeff * mg_ue2_64(k, j)
      end do
    end do
    do jc = 1, MG_M3
      j = 2 * jc
      do ic = 1, MG_N3
        mg_f3_64(ic, jc) = mg_re2_64(ic, j) + 0.5_dp * (mg_re2_64(ic, j-1) + mg_re2_64(ic, j+1))
      end do
    end do

    ! Exact L3 solve (24x49 DST+Thomas)
    mg_w3_64 = matmul(mg_S3_fwd64, mg_f3_64)
    do k = 1, MG_N3
      mg_w3_64(k, 1) = mg_w3_64(k, 1) * mg_inv_d3_64(k, 1)
    end do
    do j = 2, MG_M3
      do k = 1, MG_N3
        mg_w3_64(k, j) = (mg_w3_64(k, j) + mg_w3_64(k, j-1)) * mg_inv_d3_64(k, j)
      end do
    end do
    do j = MG_M3 - 1, 1, -1
      do k = 1, MG_N3
        mg_w3_64(k, j) = mg_w3_64(k, j) + mg_inv_d3_64(k, j) * mg_w3_64(k, j+1)
      end do
    end do
    mg_u3_64(1:MG_N3, 1:MG_M3) = matmul(mg_S3_inv64, mg_w3_64)

    ! Prolong L3 -> L2 + L2 post-smooth
    do jc = 1, MG_M3
      j = 2 * jc
      do ic = 1, MG_N3
        mg_ue2_64(ic, j)   = mg_ue2_64(ic, j)   + mg_u3_64(ic, jc)
        mg_ue2_64(ic, j-1) = mg_ue2_64(ic, j-1) + 0.5_dp * (mg_u3_64(ic, jc-1) + mg_u3_64(ic, jc))
      end do
      do ic = 1, MG_NO2
        mg_uo2_64(ic, j)   = mg_uo2_64(ic, j)   + 0.5_dp * (mg_u3_64(ic-1, jc) + mg_u3_64(ic, jc))
        mg_uo2_64(ic, j-1) = mg_uo2_64(ic, j-1) + 0.25_dp * (mg_u3_64(ic-1, jc-1) + mg_u3_64(ic, jc-1) &
                             + mg_u3_64(ic-1, jc) + mg_u3_64(ic, jc))
      end do
    end do
    do ic = 1, MG_N3
      mg_ue2_64(ic, MG_M2) = mg_ue2_64(ic, MG_M2) + 0.5_dp * mg_u3_64(ic, MG_M3)
    end do
    do ic = 1, MG_NO2
      mg_uo2_64(ic, MG_M2) = mg_uo2_64(ic, MG_M2) + 0.25_dp * (mg_u3_64(ic-1, MG_M3) + mg_u3_64(ic, MG_M3))
    end do

    id = inv_d_line64(1)
    do k = 1, MG_NO2
      mg_uo2_64(k, 1) = (inv_kappa2 * (mg_fo2_64(k, 1) + mg_ue2_64(k-1, 1) + mg_ue2_64(k, 1))) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line64(j)
      do k = 1, MG_NO2
        mg_uo2_64(k, j) = (inv_kappa2 * (mg_fo2_64(k, j) + mg_ue2_64(k-1, j) + mg_ue2_64(k, j)) + mg_uo2_64(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line64(j)
      do k = 1, MG_NO2
        mg_uo2_64(k, j) = mg_uo2_64(k, j) + id * mg_uo2_64(k, j+1)
      end do
    end do
    id = inv_d_line64(1)
    do k = 1, MG_NE2
      mg_ue2_64(k, 1) = (inv_kappa2 * (mg_fe2_64(k, 1) + mg_uo2_64(k, 1) + mg_uo2_64(k+1, 1))) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line64(j)
      do k = 1, MG_NE2
        mg_ue2_64(k, j) = (inv_kappa2 * (mg_fe2_64(k, j) + mg_uo2_64(k, j) + mg_uo2_64(k+1, j)) + mg_ue2_64(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line64(j)
      do k = 1, MG_NE2
        mg_ue2_64(k, j) = mg_ue2_64(k, j) + id * mg_ue2_64(k, j+1)
      end do
    end do

    do j = 1, MG_M2
      do k = 1, MG_NO2
        mg_uc2_64(2*k - 1, j) = mg_uo2_64(k, j)
      end do
      do k = 1, MG_NE2
        mg_uc2_64(2*k, j) = mg_ue2_64(k, j)
      end do
    end do
  end subroutine mg_solve_l2_l3_64

  subroutine solve_mg_64_par(tid, nt, lsense, Om, Ps, cycles)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: cycles
    integer(C_INT) :: nt_c
    integer :: ms0, me0, ms1, me1, i, j, k, jc, ic, cyc, t, bslot
    real(dp) :: loc_r, r_inf, rval
    integer, parameter :: MAX_CYC = 25

    nt_c = int(nt, C_INT)
    ms0 = mg0_m_s(tid); me0 = mg0_m_e(tid)
    ms1 = mg1_m_s(tid); me1 = mg1_m_e(tid)
    bslot = 0

    loc_r = 0.0_dp
    do j = ms0, me0
      do k = 1, MG_NO0
        i = 2 * k
        rval = dxx_DM2(i, j+1) * Om(i, j+1) + Ps(i+1, j+1) + Ps(i-1, j+1) &
               + kappa2 * (Ps(i, j+2) + Ps(i, j)) - diag_coeff * Ps(i, j+1)
        mg_fo0_64(k, j) = rval
        mg_uo0_64(k, j) = 0.0_dp
        loc_r = max(loc_r, abs(rval))
      end do
      do k = 1, MG_NE0
        i = 2 * k + 1
        rval = dxx_DM2(i, j+1) * Om(i, j+1) + Ps(i+1, j+1) + Ps(i-1, j+1) &
               + kappa2 * (Ps(i, j+2) + Ps(i, j)) - diag_coeff * Ps(i, j+1)
        mg_fe0_64(k, j) = rval
        mg_ue0_64(k, j) = 0.0_dp
        loc_r = max(loc_r, abs(rval))
      end do
    end do

    tred64(1, tid, bslot) = loc_r
    call spin_barrier_wait(nt_c, lsense)
    r_inf = tred64(1, 1, bslot)
    do t = 2, nt
      r_inf = max(r_inf, tred64(1, t, bslot))
    end do
    bslot = 1 - bslot

    cycles = 0
    if (r_inf <= TOL_VAL) return

    do cyc = 1, MAX_CYC
      cycles = cyc

      ! L0 pre-smooth (parallel across k, 128B aligned!)
      call mg_zebra_even_slice_64(mg0_ke_s(tid), mg0_ke_e(tid), MG_LD0, MG_M0, &
                                  mg_ue0_64, mg_uo0_64, mg_fe0_64, cyc == 1)
      call spin_barrier_wait(nt_c, lsense)
      call mg_zebra_odd_slice_64(mg0_ko_s(tid), mg0_ko_e(tid), MG_LD0, MG_M0, &
                                 mg_ue0_64, mg_uo0_64, mg_fo0_64)
      call spin_barrier_wait(nt_c, lsense)

      ! L0 residual on Even cols (parallel across j)
      do j = ms0, me0
        do k = 1, MG_NE0
          mg_re0_64(k, j) = mg_fe0_64(k, j) + mg_uo0_64(k, j) + mg_uo0_64(k+1, j) &
                            + kappa2 * (mg_ue0_64(k, j-1) + mg_ue0_64(k, j+1)) - diag_coeff * mg_ue0_64(k, j)
        end do
      end do
      call spin_barrier_wait(nt_c, lsense)

      ! Restrict L0 -> L1 (parallel across jc = ms1..me1)
      do jc = ms1, me1
        j = 2 * jc
        do ic = 1, MG_NO1
          k = 2 * ic - 1
          mg_fo1_64(ic, jc) = mg_re0_64(k, j) + 0.5_dp * (mg_re0_64(k, j-1) + mg_re0_64(k, j+1))
        end do
        do ic = 1, MG_NE1
          k = 2 * ic
          mg_fe1_64(ic, jc) = mg_re0_64(k, j) + 0.5_dp * (mg_re0_64(k, j-1) + mg_re0_64(k, j+1))
        end do
      end do
      call spin_barrier_wait(nt_c, lsense)

      ! L1 pre-smooth (parallel across k, 128B aligned!)
      call mg_zebra_even_slice_64(mg1_ke_s(tid), mg1_ke_e(tid), MG_LD1, MG_M1, &
                                  mg_ue1_64, mg_uo1_64, mg_fe1_64, .true.)
      call spin_barrier_wait(nt_c, lsense)
      call mg_zebra_odd_slice_64(mg1_ko_s(tid), mg1_ko_e(tid), MG_LD1, MG_M1, &
                                 mg_ue1_64, mg_uo1_64, mg_fo1_64)
      call spin_barrier_wait(nt_c, lsense)

      ! L2 + L3 coarse solve on tid == 1
      if (tid == 1) then
        call mg_solve_l2_l3_64()
        call mg_prolong_slice_64(1, MG_M2, MG_N2, MG_M2, mg_uc2_64, MG_LD1, MG_NO1, MG_M1, mg_ue1_64, mg_uo1_64)
      end if
      call spin_barrier_wait(nt_c, lsense)

      ! L1 post-smooth (parallel across k)
      call mg_zebra_odd_slice_64(mg1_ko_s(tid), mg1_ko_e(tid), MG_LD1, MG_M1, &
                                 mg_ue1_64, mg_uo1_64, mg_fo1_64)
      call spin_barrier_wait(nt_c, lsense)
      call mg_zebra_even_slice_64(mg1_ke_s(tid), mg1_ke_e(tid), MG_LD1, MG_M1, &
                                  mg_ue1_64, mg_uo1_64, mg_fe1_64, .false.)
      call spin_barrier_wait(nt_c, lsense)

      ! Unpack L1 into mg_uc1_64 (parallel across j)
      do j = ms1, me1
        do k = 1, MG_NO1
          mg_uc1_64(2*k - 1, j) = mg_uo1_64(k, j)
        end do
        do k = 1, MG_NE1
          mg_uc1_64(2*k, j) = mg_ue1_64(k, j)
        end do
      end do
      call spin_barrier_wait(nt_c, lsense)

      ! Prolong L1 -> L0 (parallel across jc = ms1..me1)
      call mg_prolong_slice_64(ms1, me1, MG_N1, MG_M1, mg_uc1_64, MG_LD0, MG_NO0, MG_M0, mg_ue0_64, mg_uo0_64)
      call spin_barrier_wait(nt_c, lsense)

      ! L0 post-smooth: Odd -> Even (parallel across k)
      call mg_zebra_odd_slice_64(mg0_ko_s(tid), mg0_ko_e(tid), MG_LD0, MG_M0, &
                                 mg_ue0_64, mg_uo0_64, mg_fo0_64)
      call spin_barrier_wait(nt_c, lsense)
      call mg_zebra_even_slice_64(mg0_ke_s(tid), mg0_ke_e(tid), MG_LD0, MG_M0, &
                                  mg_ue0_64, mg_uo0_64, mg_fe0_64, .false.)
      call spin_barrier_wait(nt_c, lsense)

      ! Residual check on L0 Odd columns (Even cols have 0 residual after zebra_even!)
      loc_r = 0.0_dp
      do j = ms0, me0
        do k = 1, MG_NO0
          rval = mg_fo0_64(k, j) + mg_ue0_64(k-1, j) + mg_ue0_64(k, j) &
                 + kappa2 * (mg_uo0_64(k, j-1) + mg_uo0_64(k, j+1)) - diag_coeff * mg_uo0_64(k, j)
          loc_r = max(loc_r, abs(rval))
        end do
      end do

      tred64(1, tid, bslot) = loc_r
      call spin_barrier_wait(nt_c, lsense)
      r_inf = tred64(1, 1, bslot)
      do t = 2, nt
        r_inf = max(r_inf, tred64(1, t, bslot))
      end do
      bslot = 1 - bslot
      if (r_inf <= TOL_VAL) exit
    end do

    ! Accumulate e0 into Ps
    do j = ms0, me0
      do k = 1, MG_NO0
        Ps(2*k, j+1) = Ps(2*k, j+1) + mg_uo0_64(k, j)
      end do
      do k = 1, MG_NE0
        Ps(2*k + 1, j+1) = Ps(2*k + 1, j+1) + mg_ue0_64(k, j)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_mg_64_par

  ! --- FP32 Parallel MG helpers ---
  subroutine mg_zebra_even_slice_32(ks, ke, LD, M, ue, uo, fe, zero_uo)
    integer,  intent(in)    :: ks, ke, LD, M
    real(sp), intent(inout) :: ue(0:LD-1, 0:M+1)
    real(sp), intent(in)    :: uo(1:LD, 0:M+1), fe(1:LD, 1:M)
    logical,  intent(in)    :: zero_uo
    integer :: j, k
    real(sp) :: id
    if (ks > ke) return
    if (zero_uo) then
      id = inv_d_line32(1)
      do k = ks, ke
        ue(k, 1) = (inv_kappa2_sp * fe(k, 1)) * id
      end do
      do j = 2, M
        id = inv_d_line32(j)
        do k = ks, ke
          ue(k, j) = (inv_kappa2_sp * fe(k, j) + ue(k, j-1)) * id
        end do
      end do
    else
      id = inv_d_line32(1)
      do k = ks, ke
        ue(k, 1) = (inv_kappa2_sp * (fe(k, 1) + uo(k, 1) + uo(k+1, 1))) * id
      end do
      do j = 2, M
        id = inv_d_line32(j)
        do k = ks, ke
          ue(k, j) = (inv_kappa2_sp * (fe(k, j) + uo(k, j) + uo(k+1, j)) + ue(k, j-1)) * id
        end do
      end do
    end if
    do j = M - 1, 1, -1
      id = inv_d_line32(j)
      do k = ks, ke
        ue(k, j) = ue(k, j) + id * ue(k, j+1)
      end do
    end do
  end subroutine mg_zebra_even_slice_32

  subroutine mg_zebra_odd_slice_32(ks, ke, LD, M, ue, uo, fo)
    integer,  intent(in)    :: ks, ke, LD, M
    real(sp), intent(in)    :: ue(0:LD-1, 0:M+1), fo(1:LD, 1:M)
    real(sp), intent(inout) :: uo(1:LD, 0:M+1)
    integer :: j, k
    real(sp) :: id
    if (ks > ke) return
    id = inv_d_line32(1)
    do k = ks, ke
      uo(k, 1) = (inv_kappa2_sp * (fo(k, 1) + ue(k-1, 1) + ue(k, 1))) * id
    end do
    do j = 2, M
      id = inv_d_line32(j)
      do k = ks, ke
        uo(k, j) = (inv_kappa2_sp * (fo(k, j) + ue(k-1, j) + ue(k, j)) + uo(k, j-1)) * id
      end do
    end do
    do j = M - 1, 1, -1
      id = inv_d_line32(j)
      do k = ks, ke
        uo(k, j) = uo(k, j) + id * uo(k, j+1)
      end do
    end do
  end subroutine mg_zebra_odd_slice_32

  subroutine mg_prolong_slice_32(jcs, jce, Nc, Mc, uc, LD_f, No_f, M_f, ue_f, uo_f)
    integer,  intent(in)    :: jcs, jce, Nc, Mc, LD_f, No_f, M_f
    real(sp), intent(in)    :: uc(0:Nc+1, 0:Mc+1)
    real(sp), intent(inout) :: ue_f(0:LD_f-1, 0:M_f+1), uo_f(1:LD_f, 0:M_f+1)
    integer :: jc, ic, jf
    do jc = jcs, jce
      jf = 2 * jc
      do ic = 1, Nc
        ue_f(ic, jf)   = ue_f(ic, jf)   + uc(ic, jc)
        ue_f(ic, jf-1) = ue_f(ic, jf-1) + 0.5_sp * (uc(ic, jc-1) + uc(ic, jc))
      end do
      do ic = 1, No_f
        uo_f(ic, jf)   = uo_f(ic, jf)   + 0.5_sp * (uc(ic-1, jc) + uc(ic, jc))
        uo_f(ic, jf-1) = uo_f(ic, jf-1) + 0.25_sp * (uc(ic-1, jc-1) + uc(ic, jc-1) + uc(ic-1, jc) + uc(ic, jc))
      end do
    end do
    if (jce == Mc) then
      jf = M_f
      do ic = 1, Nc
        ue_f(ic, jf) = ue_f(ic, jf) + 0.5_sp * uc(ic, Mc)
      end do
      do ic = 1, No_f
        uo_f(ic, jf) = uo_f(ic, jf) + 0.25_sp * (uc(ic-1, Mc) + uc(ic, Mc))
      end do
    end if
  end subroutine mg_prolong_slice_32

  subroutine mg_solve_l2_l3_32()
    integer :: j, k, jc, ic
    real(sp) :: id
    do j = 1, MG_M1
      do k = 1, MG_NE1
        mg_re1_32(k, j) = mg_fe1_32(k, j) + mg_uo1_32(k, j) + mg_uo1_32(k+1, j) &
                          + kappa2_sp * (mg_ue1_32(k, j-1) + mg_ue1_32(k, j+1)) - diag_coeff_sp * mg_ue1_32(k, j)
      end do
    end do
    do jc = 1, MG_M2
      j = 2 * jc
      do ic = 1, MG_NO2
        k = 2 * ic - 1
        mg_fo2_32(ic, jc) = mg_re1_32(k, j) + 0.5_sp * (mg_re1_32(k, j-1) + mg_re1_32(k, j+1))
      end do
      do ic = 1, MG_NE2
        k = 2 * ic
        mg_fe2_32(ic, jc) = mg_re1_32(k, j) + 0.5_sp * (mg_re1_32(k, j-1) + mg_re1_32(k, j+1))
      end do
    end do

    id = inv_d_line32(1)
    do k = 1, MG_NE2
      mg_ue2_32(k, 1) = (inv_kappa2_sp * mg_fe2_32(k, 1)) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line32(j)
      do k = 1, MG_NE2
        mg_ue2_32(k, j) = (inv_kappa2_sp * mg_fe2_32(k, j) + mg_ue2_32(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line32(j)
      do k = 1, MG_NE2
        mg_ue2_32(k, j) = mg_ue2_32(k, j) + id * mg_ue2_32(k, j+1)
      end do
    end do
    id = inv_d_line32(1)
    do k = 1, MG_NO2
      mg_uo2_32(k, 1) = (inv_kappa2_sp * (mg_fo2_32(k, 1) + mg_ue2_32(k-1, 1) + mg_ue2_32(k, 1))) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line32(j)
      do k = 1, MG_NO2
        mg_uo2_32(k, j) = (inv_kappa2_sp * (mg_fo2_32(k, j) + mg_ue2_32(k-1, j) + mg_ue2_32(k, j)) + mg_uo2_32(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line32(j)
      do k = 1, MG_NO2
        mg_uo2_32(k, j) = mg_uo2_32(k, j) + id * mg_uo2_32(k, j+1)
      end do
    end do

    do j = 1, MG_M2
      do k = 1, MG_NE2
        mg_re2_32(k, j) = mg_fe2_32(k, j) + mg_uo2_32(k, j) + mg_uo2_32(k+1, j) &
                          + kappa2_sp * (mg_ue2_32(k, j-1) + mg_ue2_32(k, j+1)) - diag_coeff_sp * mg_ue2_32(k, j)
      end do
    end do
    do jc = 1, MG_M3
      j = 2 * jc
      do ic = 1, MG_N3
        mg_f3_32(ic, jc) = mg_re2_32(ic, j) + 0.5_sp * (mg_re2_32(ic, j-1) + mg_re2_32(ic, j+1))
      end do
    end do

    mg_w3_32 = matmul(mg_S3_fwd32, mg_f3_32)
    do k = 1, MG_N3
      mg_w3_32(k, 1) = mg_w3_32(k, 1) * mg_inv_d3_32(k, 1)
    end do
    do j = 2, MG_M3
      do k = 1, MG_N3
        mg_w3_32(k, j) = (mg_w3_32(k, j) + mg_w3_32(k, j-1)) * mg_inv_d3_32(k, j)
      end do
    end do
    do j = MG_M3 - 1, 1, -1
      do k = 1, MG_N3
        mg_w3_32(k, j) = mg_w3_32(k, j) + mg_inv_d3_32(k, j) * mg_w3_32(k, j+1)
      end do
    end do
    mg_u3_32(1:MG_N3, 1:MG_M3) = matmul(mg_S3_inv32, mg_w3_32)

    do jc = 1, MG_M3
      j = 2 * jc
      do ic = 1, MG_N3
        mg_ue2_32(ic, j)   = mg_ue2_32(ic, j)   + mg_u3_32(ic, jc)
        mg_ue2_32(ic, j-1) = mg_ue2_32(ic, j-1) + 0.5_sp * (mg_u3_32(ic, jc-1) + mg_u3_32(ic, jc))
      end do
      do ic = 1, MG_NO2
        mg_uo2_32(ic, j)   = mg_uo2_32(ic, j)   + 0.5_sp * (mg_u3_32(ic-1, jc) + mg_u3_32(ic, jc))
        mg_uo2_32(ic, j-1) = mg_uo2_32(ic, j-1) + 0.25_sp * (mg_u3_32(ic-1, jc-1) + mg_u3_32(ic, jc-1) &
                             + mg_u3_32(ic-1, jc) + mg_u3_32(ic, jc))
      end do
    end do
    do ic = 1, MG_N3
      mg_ue2_32(ic, MG_M2) = mg_ue2_32(ic, MG_M2) + 0.5_sp * mg_u3_32(ic, MG_M3)
    end do
    do ic = 1, MG_NO2
      mg_uo2_32(ic, MG_M2) = mg_uo2_32(ic, MG_M2) + 0.25_sp * (mg_u3_32(ic-1, MG_M3) + mg_u3_32(ic, MG_M3))
    end do

    id = inv_d_line32(1)
    do k = 1, MG_NO2
      mg_uo2_32(k, 1) = (inv_kappa2_sp * (mg_fo2_32(k, 1) + mg_ue2_32(k-1, 1) + mg_ue2_32(k, 1))) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line32(j)
      do k = 1, MG_NO2
        mg_uo2_32(k, j) = (inv_kappa2_sp * (mg_fo2_32(k, j) + mg_ue2_32(k-1, j) + mg_ue2_32(k, j)) + mg_uo2_32(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line32(j)
      do k = 1, MG_NO2
        mg_uo2_32(k, j) = mg_uo2_32(k, j) + id * mg_uo2_32(k, j+1)
      end do
    end do
    id = inv_d_line32(1)
    do k = 1, MG_NE2
      mg_ue2_32(k, 1) = (inv_kappa2_sp * (mg_fe2_32(k, 1) + mg_uo2_32(k, 1) + mg_uo2_32(k+1, 1))) * id
    end do
    do j = 2, MG_M2
      id = inv_d_line32(j)
      do k = 1, MG_NE2
        mg_ue2_32(k, j) = (inv_kappa2_sp * (mg_fe2_32(k, j) + mg_uo2_32(k, j) + mg_uo2_32(k+1, j)) + mg_ue2_32(k, j-1)) * id
      end do
    end do
    do j = MG_M2 - 1, 1, -1
      id = inv_d_line32(j)
      do k = 1, MG_NE2
        mg_ue2_32(k, j) = mg_ue2_32(k, j) + id * mg_ue2_32(k, j+1)
      end do
    end do

    do j = 1, MG_M2
      do k = 1, MG_NO2
        mg_uc2_32(2*k - 1, j) = mg_uo2_32(k, j)
      end do
      do k = 1, MG_NE2
        mg_uc2_32(2*k, j) = mg_ue2_32(k, j)
      end do
    end do
  end subroutine mg_solve_l2_l3_32

  subroutine solve_mg_32_par(tid, nt, lsense, Om, Ps, cycles)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer,        intent(out)   :: cycles
    integer(C_INT) :: nt_c
    integer :: ms0, me0, ms1, me1, i, j, k, jc, ic, cyc, pass, t, bslot
    real(dp) :: r64, loc_r64, r_inf
    real(sp) :: loc_r32, r32_inf, rval, tol_sp
    integer, parameter :: MAX_CYC = 25

    nt_c = int(nt, C_INT)
    ms0 = mg0_m_s(tid); me0 = mg0_m_e(tid)
    ms1 = mg1_m_s(tid); me1 = mg1_m_e(tid)
    cycles = 0
    bslot = 0

    do pass = 1, 3
      loc_r64 = 0.0_dp
      do j = ms0, me0
        do k = 1, MG_NO0
          i = 2 * k
          r64 = dxx_DM2(i, j+1) * Om(i, j+1) + Ps(i+1, j+1) + Ps(i-1, j+1) &
                + kappa2 * (Ps(i, j+2) + Ps(i, j)) - diag_coeff * Ps(i, j+1)
          loc_r64 = max(loc_r64, abs(r64))
          mg_fo0_32(k, j) = real(r64, sp)
          mg_uo0_32(k, j) = 0.0_sp
        end do
        do k = 1, MG_NE0
          i = 2 * k + 1
          r64 = dxx_DM2(i, j+1) * Om(i, j+1) + Ps(i+1, j+1) + Ps(i-1, j+1) &
                + kappa2 * (Ps(i, j+2) + Ps(i, j)) - diag_coeff * Ps(i, j+1)
          loc_r64 = max(loc_r64, abs(r64))
          mg_fe0_32(k, j) = real(r64, sp)
          mg_ue0_32(k, j) = 0.0_sp
        end do
      end do

      tred64(1, tid, bslot) = loc_r64
      call spin_barrier_wait(nt_c, lsense)
      r_inf = tred64(1, 1, bslot)
      do t = 2, nt
        r_inf = max(r_inf, tred64(1, t, bslot))
      end do
      bslot = 1 - bslot
      if (r_inf <= TOL_VAL) exit

      if (tid == 1) diag_refinement_passes_total = diag_refinement_passes_total + 1
      tol_sp = max(0.8_sp * real(TOL_VAL, sp), 1.0e-5_sp * real(r_inf, sp))

      do cyc = 1, MAX_CYC
        cycles = cycles + 1

        call mg_zebra_even_slice_32(mg0_ke_s(tid), mg0_ke_e(tid), MG_LD0, MG_M0, &
                                    mg_ue0_32, mg_uo0_32, mg_fe0_32, cyc == 1)
        call spin_barrier_wait(nt_c, lsense)
        call mg_zebra_odd_slice_32(mg0_ko_s(tid), mg0_ko_e(tid), MG_LD0, MG_M0, &
                                   mg_ue0_32, mg_uo0_32, mg_fo0_32)
        call spin_barrier_wait(nt_c, lsense)

        do j = ms0, me0
          do k = 1, MG_NE0
            mg_re0_32(k, j) = mg_fe0_32(k, j) + mg_uo0_32(k, j) + mg_uo0_32(k+1, j) &
                              + kappa2_sp * (mg_ue0_32(k, j-1) + mg_ue0_32(k, j+1)) - diag_coeff_sp * mg_ue0_32(k, j)
          end do
        end do
        call spin_barrier_wait(nt_c, lsense)

        do jc = ms1, me1
          j = 2 * jc
          do ic = 1, MG_NO1
            k = 2 * ic - 1
            mg_fo1_32(ic, jc) = mg_re0_32(k, j) + 0.5_sp * (mg_re0_32(k, j-1) + mg_re0_32(k, j+1))
          end do
          do ic = 1, MG_NE1
            k = 2 * ic
            mg_fe1_32(ic, jc) = mg_re0_32(k, j) + 0.5_sp * (mg_re0_32(k, j-1) + mg_re0_32(k, j+1))
          end do
        end do
        call spin_barrier_wait(nt_c, lsense)

        call mg_zebra_even_slice_32(mg1_ke_s(tid), mg1_ke_e(tid), MG_LD1, MG_M1, &
                                    mg_ue1_32, mg_uo1_32, mg_fe1_32, .true.)
        call spin_barrier_wait(nt_c, lsense)
        call mg_zebra_odd_slice_32(mg1_ko_s(tid), mg1_ko_e(tid), MG_LD1, MG_M1, &
                                   mg_ue1_32, mg_uo1_32, mg_fo1_32)
        call spin_barrier_wait(nt_c, lsense)

        if (tid == 1) then
          call mg_solve_l2_l3_32()
          call mg_prolong_slice_32(1, MG_M2, MG_N2, MG_M2, mg_uc2_32, MG_LD1, MG_NO1, MG_M1, mg_ue1_32, mg_uo1_32)
        end if
        call spin_barrier_wait(nt_c, lsense)

        call mg_zebra_odd_slice_32(mg1_ko_s(tid), mg1_ko_e(tid), MG_LD1, MG_M1, &
                                   mg_ue1_32, mg_uo1_32, mg_fo1_32)
        call spin_barrier_wait(nt_c, lsense)
        call mg_zebra_even_slice_32(mg1_ke_s(tid), mg1_ke_e(tid), MG_LD1, MG_M1, &
                                    mg_ue1_32, mg_uo1_32, mg_fe1_32, .false.)
        call spin_barrier_wait(nt_c, lsense)

        do j = ms1, me1
          do k = 1, MG_NO1
            mg_uc1_32(2*k - 1, j) = mg_uo1_32(k, j)
          end do
          do k = 1, MG_NE1
            mg_uc1_32(2*k, j) = mg_ue1_32(k, j)
          end do
        end do
        call spin_barrier_wait(nt_c, lsense)

        call mg_prolong_slice_32(ms1, me1, MG_N1, MG_M1, mg_uc1_32, MG_LD0, MG_NO0, MG_M0, mg_ue0_32, mg_uo0_32)
        call spin_barrier_wait(nt_c, lsense)

        call mg_zebra_odd_slice_32(mg0_ko_s(tid), mg0_ko_e(tid), MG_LD0, MG_M0, &
                                   mg_ue0_32, mg_uo0_32, mg_fo0_32)
        call spin_barrier_wait(nt_c, lsense)
        call mg_zebra_even_slice_32(mg0_ke_s(tid), mg0_ke_e(tid), MG_LD0, MG_M0, &
                                    mg_ue0_32, mg_uo0_32, mg_fe0_32, .false.)
        call spin_barrier_wait(nt_c, lsense)

        loc_r32 = 0.0_sp
        do j = ms0, me0
          do k = 1, MG_NO0
            rval = mg_fo0_32(k, j) + mg_ue0_32(k-1, j) + mg_ue0_32(k, j) &
                   + kappa2_sp * (mg_uo0_32(k, j-1) + mg_uo0_32(k, j+1)) - diag_coeff_sp * mg_uo0_32(k, j)
            loc_r32 = max(loc_r32, abs(rval))
          end do
        end do

        tred32(1, tid, bslot) = loc_r32
        call spin_barrier_wait(nt_c, lsense)
        r32_inf = tred32(1, 1, bslot)
        do t = 2, nt
          r32_inf = max(r32_inf, tred32(1, t, bslot))
        end do
        bslot = 1 - bslot
        if (r32_inf <= tol_sp) exit
      end do

      do j = ms0, me0
        do k = 1, MG_NO0
          Ps(2*k, j+1) = Ps(2*k, j+1) + real(mg_uo0_32(k, j), dp)
        end do
        do k = 1, MG_NE0
          Ps(2*k + 1, j+1) = Ps(2*k + 1, j+1) + real(mg_ue0_32(k, j), dp)
        end do
      end do
      call spin_barrier_wait(nt_c, lsense)
      if (tol_sp <= 0.85_sp * real(TOL_VAL, sp)) exit
    end do
  end subroutine solve_mg_32_par

  ! =====================================================================
  ! SOLVER 5: HOCKNEY FOURIER-TRIDIAGONAL (Hoisted Parallel FFTW + SIMD Thomas)
  ! =====================================================================
  subroutine solve_dst_thomas_64_par(tid, nt, lsense, Om, Ps)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer(C_INT) :: nt_c
    integer :: js, je, ks, ke, i, j, k
    real(dp) :: inv_2n, scale_bc_x

    nt_c = int(nt, C_INT)
    js = j1_s(tid); je = j1_e(tid)
    ks = kx_s(tid); ke = kx_e(tid)
    inv_2n     = 1.0_dp / real(2 * (NX + 1), dp)
    scale_bc_x = inv_kappa2 * inv_2n

    ! Fill thread's rows + fold BCs -> immediate forward 1D DST-I
    do j = js, je
      do i = 1, NX
        dst_buf64(i, j) = dxx_DM2(i+1, j+1) * Om(i+1, j+1) * scale_bc_x
      end do
      dst_buf64(1, j)  = dst_buf64(1, j)  + Ps(1, j+1) * scale_bc_x
      dst_buf64(NX, j) = dst_buf64(NX, j) + Ps(NXM, j+1) * scale_bc_x
    end do
    if (js == 1) then
      do i = 1, NX
        dst_buf64(i, 1) = dst_buf64(i, 1) + Ps(i+1, 1) * inv_2n
      end do
    end if
    if (je == MY) then
      do i = 1, NX
        dst_buf64(i, MY) = dst_buf64(i, MY) + Ps(i+1, MYM) * inv_2n
      end do
    end if

    call fftw_execute_r2r(plan_x64(tid), dst_buf64(:, js:je), dst_buf64(:, js:je))
    call spin_barrier_wait(nt_c, lsense)

    ! Parallel SIMD Thomas across modes k = ks..ke
    do k = ks, ke
      dst_buf64(k, 1) = dst_buf64(k, 1) * dst1d_inv_d64(k, 1)
    end do
    do j = 2, MY
      do k = ks, ke
        dst_buf64(k, j) = (dst_buf64(k, j) + dst_buf64(k, j-1)) * dst1d_inv_d64(k, j)
      end do
    end do
    do j = MY - 1, 1, -1
      do k = ks, ke
        dst_buf64(k, j) = dst_buf64(k, j) + dst1d_inv_d64(k, j) * dst_buf64(k, j+1)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    ! Inverse 1D DST-I + scatter back to Ps on thread's rows
    call fftw_execute_r2r(plan_x64(tid), dst_buf64(:, js:je), dst_buf64(:, js:je))
    do j = js, je
      do i = 1, NX
        Ps(i+1, j+1) = dst_buf64(i, j)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_dst_thomas_64_par

  subroutine solve_dst_thomas_32_par(tid, nt, lsense, Om, Ps)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer(C_INT) :: nt_c
    integer :: js, je, ks, ke, i, j, k
    real(dp) :: scale_r, r64

    nt_c = int(nt, C_INT)
    js = j1_s(tid); je = j1_e(tid)
    ks = kx_s(tid); ke = kx_e(tid)
    scale_r = inv_kappa2 / real(2 * (NX + 1), dp)
    if (tid == 1) diag_refinement_passes_total = diag_refinement_passes_total + 1

    ! Fused FP64 residual -> scaled FP32 buffer -> immediate forward 1D FP32 DST-I
    do j = js, je
      do i = 1, NX
        r64 = dxx_DM2(i+1, j+1) * Om(i+1, j+1) + Ps(i+2, j+1) + Ps(i, j+1) &
              + kappa2 * (Ps(i+1, j+2) + Ps(i+1, j)) - diag_coeff * Ps(i+1, j+1)
        dst_buf32(i, j) = real(r64 * scale_r, sp)
      end do
    end do

    call fftwf_execute_r2r(plan_x32(tid), dst_buf32(:, js:je), dst_buf32(:, js:je))
    call spin_barrier_wait(nt_c, lsense)

    do k = ks, ke
      dst_buf32(k, 1) = dst_buf32(k, 1) * dst1d_inv_d32(k, 1)
    end do
    do j = 2, MY
      do k = ks, ke
        dst_buf32(k, j) = (dst_buf32(k, j) + dst_buf32(k, j-1)) * dst1d_inv_d32(k, j)
      end do
    end do
    do j = MY - 1, 1, -1
      do k = ks, ke
        dst_buf32(k, j) = dst_buf32(k, j) + dst1d_inv_d32(k, j) * dst_buf32(k, j+1)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    call fftwf_execute_r2r(plan_x32(tid), dst_buf32(:, js:je), dst_buf32(:, js:je))
    do j = js, je
      do i = 1, NX
        Ps(i+1, j+1) = Ps(i+1, j+1) + real(dst_buf32(i, j), dp)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_dst_thomas_32_par

  ! =====================================================================
  ! SOLVER 6: FUSED PARALLEL 2D SPECTRAL DST-I (X-DST -> L1 Y-DST*inv*Y-DST -> X-DST)
  ! =====================================================================
  subroutine solve_dst2d_64_par(tid, nt, lsense, Om, Ps)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer(C_INT) :: nt_c
    integer :: js, je, ks, ke, i, j, k

    nt_c = int(nt, C_INT)
    js = j1_s(tid); je = j1_e(tid)
    ks = kx_s(tid); ke = kx_e(tid)

    ! Fill RHS + BCs for (-L)Psi = s + bc -> immediate forward X-DST
    do j = js, je
      do i = 1, NX
        dst_buf64(i, j) = dxx_DM2(i+1, j+1) * Om(i+1, j+1)
      end do
      dst_buf64(1, j)  = dst_buf64(1, j)  + Ps(1, j+1)
      dst_buf64(NX, j) = dst_buf64(NX, j) + Ps(NXM, j+1)
    end do
    if (js == 1) then
      do i = 1, NX
        dst_buf64(i, 1) = dst_buf64(i, 1) + kappa2 * Ps(i+1, 1)
      end do
    end if
    if (je == MY) then
      do i = 1, NX
        dst_buf64(i, MY) = dst_buf64(i, MY) + kappa2 * Ps(i+1, MYM)
      end do
    end if

    call fftw_execute_r2r(plan_x64(tid), dst_buf64(:, js:je), dst_buf64(:, js:je))
    call spin_barrier_wait(nt_c, lsense)

    ! L1-resident Y-DST + spectral multiply + inverse Y-DST per column k
    do k = ks, ke
      do j = 1, MY
        dst_ycol64(j, tid) = dst_buf64(k, j)
      end do
      call fftw_execute_r2r(plan_y64, dst_ycol64(:, tid), dst_ycol64(:, tid))
      do j = 1, MY
        dst_ycol64(j, tid) = dst_ycol64(j, tid) * dst2d_inv_denT64(j, k)
      end do
      call fftw_execute_r2r(plan_y64, dst_ycol64(:, tid), dst_ycol64(:, tid))
      do j = 1, MY
        dst_buf64(k, j) = dst_ycol64(j, tid)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    ! Inverse X-DST + scatter back into Ps
    call fftw_execute_r2r(plan_x64(tid), dst_buf64(:, js:je), dst_buf64(:, js:je))
    do j = js, je
      do i = 1, NX
        Ps(i+1, j+1) = dst_buf64(i, j)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_dst2d_64_par

  subroutine solve_dst2d_32_par(tid, nt, lsense, Om, Ps)
    integer,        intent(in)    :: tid, nt
    integer(C_INT), intent(inout) :: lsense
    real(dp),       intent(in)    :: Om(NXM, MYM)
    real(dp),       intent(inout) :: Ps(NXM, MYM)
    integer(C_INT) :: nt_c
    integer :: js, je, ks, ke, i, j, k
    real(dp) :: r64

    nt_c = int(nt, C_INT)
    js = j1_s(tid); je = j1_e(tid)
    ks = kx_s(tid); ke = kx_e(tid)
    if (tid == 1) diag_refinement_passes_total = diag_refinement_passes_total + 1

    ! Fused FP64 residual -> FP32 buffer -> forward X-DST
    do j = js, je
      do i = 1, NX
        r64 = dxx_DM2(i+1, j+1) * Om(i+1, j+1) + Ps(i+2, j+1) + Ps(i, j+1) &
              + kappa2 * (Ps(i+1, j+2) + Ps(i+1, j)) - diag_coeff * Ps(i+1, j+1)
        dst_buf32(i, j) = real(r64, sp)
      end do
    end do

    call fftwf_execute_r2r(plan_x32(tid), dst_buf32(:, js:je), dst_buf32(:, js:je))
    call spin_barrier_wait(nt_c, lsense)

    do k = ks, ke
      do j = 1, MY
        dst_ycol32(j, tid) = dst_buf32(k, j)
      end do
      call fftwf_execute_r2r(plan_y32, dst_ycol32(:, tid), dst_ycol32(:, tid))
      do j = 1, MY
        dst_ycol32(j, tid) = dst_ycol32(j, tid) * dst2d_inv_denT32(j, k)
      end do
      call fftwf_execute_r2r(plan_y32, dst_ycol32(:, tid), dst_ycol32(:, tid))
      do j = 1, MY
        dst_buf32(k, j) = dst_ycol32(j, tid)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)

    call fftwf_execute_r2r(plan_x32(tid), dst_buf32(:, js:je), dst_buf32(:, js:je))
    do j = js, je
      do i = 1, NX
        Ps(i+1, j+1) = Ps(i+1, j+1) + real(dst_buf32(i, j), dp)
      end do
    end do
    call spin_barrier_wait(nt_c, lsense)
  end subroutine solve_dst2d_32_par

  ! =====================================================================
  ! Hoisted single-region simulation driver (runs `steps` timesteps)
  ! Caller calls init_flow_state(flux_flag) before timing!
  ! =====================================================================
  subroutine run_simulation(solver_id, extrap_flag, mixed_flag, flux_flag, steps, &
                            measure_final_res, final_res, total_psi_iters, om_final_idx)
    integer,  intent(in)  :: solver_id, extrap_flag, mixed_flag, flux_flag, steps
    logical,  intent(in)  :: measure_final_res
    real(dp), intent(out) :: final_res
    integer,  intent(out) :: total_psi_iters, om_final_idx

    integer :: nt, tid, js, je, jas, jae, step, step_iters, om_cur, om_nxt, i, j
    integer(C_INT) :: nt_c, lsense
    integer :: local_total_iters

    nt = n_threads_active
    nt_c = int(nt, C_INT)
    total_psi_iters = 0
    final_res = -1.0_dp
    diag_refinement_passes_total = 0
    call spin_barrier_reset()

    !$omp parallel default(shared) private(tid, js, je, jas, jae, step, step_iters, om_cur, om_nxt, i, j, lsense, local_total_iters)
    tid = omp_get_thread_num() + 1
    js  = jy_s(tid);   je  = jy_e(tid)
    jas = jall_s(tid); jae = jall_e(tid)
    lsense = 0
    om_cur = 0
    local_total_iters = 0

    do step = 1, steps
      om_nxt = 1 - om_cur

      ! 1. Vorticity update
      if (flux_flag == 0) then
        call omega_slice_std(js, je, Omega_ab(:,:,om_cur), Omega_ab(:,:,om_nxt), u_field, v_field)
      else
        call omega_slice_flux(js, je, Omega_ab(:,:,om_cur), Omega_ab(:,:,om_nxt), u_field, v_field)
      end if

      ! 2. Optional temporal extrapolation (N1_EXTRAP) - independent of Omega!
      if (extrap_flag == 1) then
        call extrap_slice(step, js, je, Psi, Psi_prev)
      end if
      call spin_barrier_wait(nt_c, lsense)

      ! 3. Poisson solve for Psi
      step_iters = 1
      select case (solver_id)
      case (SOLVER_JACOBI)
        if (mixed_flag == 0) then
          call solve_jacobi_64_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        else
          call solve_jacobi_32_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        end if
      case (SOLVER_RBSOR)
        if (mixed_flag == 0) then
          call solve_rbsor_64_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        else
          call solve_rbsor_32_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        end if
      case (SOLVER_LINESOR)
        if (mixed_flag == 0) then
          call solve_linesor_64_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        else
          call solve_linesor_32_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        end if
      case (SOLVER_MG)
        if (mixed_flag == 0) then
          call solve_mg_64_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        else
          call solve_mg_32_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi, step_iters)
        end if
      case (SOLVER_DST_THOMAS)
        if (mixed_flag == 0) then
          call solve_dst_thomas_64_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi)
        else
          call solve_dst_thomas_32_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi)
        end if
      case (SOLVER_DST2D)
        if (mixed_flag == 0) then
          call solve_dst2d_64_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi)
        else
          call solve_dst2d_32_par(tid, nt, lsense, Omega_ab(:,:,om_nxt), Psi)
        end if
      end select
      local_total_iters = local_total_iters + step_iters

      ! Capture exact pre-BC discrete Poisson residual on final step (untimed run only)
      if (measure_final_res .and. step == steps .and. tid == 1) then
        final_res = poisson_residual_inf_64(Omega_ab(:,:,om_nxt), Psi)
      end if

      ! 4a. Boundary updates on tid==1 (~0.8 us)
      if (tid == 1) then
        if (flux_flag == 0) then
          call apply_bcs_std_serial(step, Omega_ab(:,:,om_nxt), Psi, u_field, v_field)
        else
          call apply_bcs_flux_serial(step, Omega_ab(:,:,om_nxt), Psi, u_field, v_field)
        end if
      end if
      call spin_barrier_wait(nt_c, lsense)

      ! 4b. Interior velocity / scaled flux update (parallel across j)
      if (flux_flag == 0) then
        do j = js, je
          do i = 2, NX + 1
            u_field(i, j) = (Psi(i, j+1) - Psi(i, j-1)) * inv_dy2_DM(i, j)
            v_field(i, j) = -(Psi(i+1, j) - Psi(i-1, j)) * inv_dx2_DM(i, j)
          end do
        end do
      else
        do j = js, je
          do i = 2, NX + 1
            u_field(i, j) = (Psi(i, j+1) - Psi(i, j-1)) * inv_dy2
            v_field(i, j) = -(Psi(i+1, j) - Psi(i-1, j)) * inv_dx2
          end do
        end do
      end if
      call spin_barrier_wait(nt_c, lsense)

      om_cur = om_nxt
    end do

    ! Deferred physical velocity reconstruction when N3_FLUX_FUSE=1
    if (flux_flag == 1) then
      do j = jas, jae
        do i = 1, NXM
          u_out(i, j) = u_field(i, j) * inv_DM(i, j)
          v_out(i, j) = v_field(i, j) * inv_DM(i, j)
        end do
      end do
    end if

    if (tid == 1) then
      total_psi_iters = local_total_iters
      om_final_idx = om_cur
    end if
    !$omp end parallel
  end subroutine run_simulation

  character(len=32) function fmt_f6(val) result(s)
    real(dp), intent(in) :: val
    character(len=32) :: tmp
    write(tmp, '(F0.6)') val
    tmp = adjustl(tmp)
    if (tmp(1:1) == '.') then
      s = '0' // trim(tmp)
    else if (tmp(1:2) == '-.') then
      s = '-0' // trim(tmp(2:))
    else
      s = trim(tmp)
    end if
  end function fmt_f6

  character(len=32) function fmt_f2(val) result(s)
    real(dp), intent(in) :: val
    character(len=32) :: tmp
    write(tmp, '(F0.2)') val
    tmp = adjustl(tmp)
    if (tmp(1:1) == '.') then
      s = '0' // trim(tmp)
    else if (tmp(1:2) == '-.') then
      s = '-0' // trim(tmp(2:))
    else
      s = trim(tmp)
    end if
  end function fmt_f2

  character(len=32) function fmt_e6(val) result(s)
    real(dp), intent(in) :: val
    character(len=32) :: tmp
    write(tmp, '(ES20.6E3)') val
    s = adjustl(tmp)
  end function fmt_e6

  subroutine compare_with_ref_bin(filepath, Om, Ps, u_arr, v_arr, ok, err_om, err_ps, err_u, err_v, err_max)
    character(len=*), intent(in) :: filepath
    real(dp), intent(in)  :: Om(NXM, MYM), Ps(NXM, MYM), u_arr(NXM, MYM), v_arr(NXM, MYM)
    logical,  intent(out) :: ok
    real(dp), intent(out) :: err_om, err_ps, err_u, err_v, err_max
    real(dp), allocatable :: ref_buf(:,:)
    integer :: u_unit, ios, i, j
    logical :: ex

    ok = .false.
    err_om = -1.0_dp; err_ps = -1.0_dp; err_u = -1.0_dp; err_v = -1.0_dp; err_max = -1.0_dp

    inquire(file=trim(filepath), exist=ex)
    if (.not. ex) return

    allocate(ref_buf(NXM, MYM))
    open(newunit=u_unit, file=trim(filepath), access='stream', form='unformatted', status='old', action='read', iostat=ios)
    if (ios /= 0) then
      deallocate(ref_buf)
      return
    end if

    err_om = 0.0_dp; err_ps = 0.0_dp; err_u = 0.0_dp; err_v = 0.0_dp
    read(u_unit, iostat=ios) ref_buf
    if (ios == 0) then
      do j = 1, MYM
        do i = 1, NXM
          err_om = max(err_om, abs(Om(i, j) - ref_buf(i, j)))
        end do
      end do
      read(u_unit, iostat=ios) ref_buf
    end if
    if (ios == 0) then
      do j = 1, MYM
        do i = 1, NXM
          err_ps = max(err_ps, abs(Ps(i, j) - ref_buf(i, j)))
        end do
      end do
      read(u_unit, iostat=ios) ref_buf
    end if
    if (ios == 0) then
      do j = 1, MYM
        do i = 1, NXM
          err_u = max(err_u, abs(u_arr(i, j) - ref_buf(i, j)))
        end do
      end do
      read(u_unit, iostat=ios) ref_buf
    end if
    if (ios == 0) then
      do j = 1, MYM
        do i = 1, NXM
          err_v = max(err_v, abs(v_arr(i, j) - ref_buf(i, j)))
        end do
      end do
      ok = .true.
      err_max = max(max(err_om, err_ps), max(err_u, err_v))
    end if

    close(u_unit)
    deallocate(ref_buf)
  end subroutine compare_with_ref_bin

end module pfi_num_core

program pfi_num
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  use omp_lib
  use pfi_num_core
  implicit none

  character(len=64)  :: solver_name = 'dst_thomas'
  character(len=128) :: label_str   = ''
  character(len=512) :: ref_dir     = ''
  character(len=512) :: arg, val_str, exact_path, jac_path
  integer :: solver_id, extrap_flag = 0, mixed_flag = 0, flux_flag = 0, check_flux_flag = 0
  integer :: repeats = -1, warmup = 2, steps = 20, threads_req = -1, n_threads
  real(dp) :: omega_line_override = -1.0_dp
  integer :: argc, idx, i, j, rep, total_iters, saved_refinement_passes, om_idx, om_idx_f0, om_idx_f1
  logical :: ex, exact_ok, jac_ok
  real(dp) :: plan_time_ms, t0, t1, final_res, dummy_res
  real(dp), allocatable :: times_ms(:), sorted_ms(:)
  real(dp), allocatable :: sv_om(:,:), sv_ps(:,:), sv_u(:,:), sv_v(:,:)
  real(dp) :: fdiff_om, fdiff_ps, fdiff_u, fdiff_v, fdiff_max
  real(dp) :: median_ms, mean_ms, min_ms, max_ms, std_ms, var_ms, tmp_val, pct
  real(dp) :: e_om, e_ps, e_u, e_v, e_max
  real(dp) :: j_om, j_ps, j_u, j_v, j_max

  argc = command_argument_count()
  idx = 1
  do while (idx <= argc)
    call get_command_argument(idx, arg)
    if (idx + 1 <= argc) then
      call get_command_argument(idx + 1, val_str)
    else
      val_str = ''
    end if

    select case (trim(arg))
    case ('--solver')
      solver_name = trim(val_str); idx = idx + 2
    case ('--extrap')
      read(val_str, *) extrap_flag; idx = idx + 2
    case ('--mixed')
      read(val_str, *) mixed_flag; idx = idx + 2
    case ('--flux')
      read(val_str, *) flux_flag; idx = idx + 2
    case ('--repeats')
      read(val_str, *) repeats; idx = idx + 2
    case ('--warmup')
      read(val_str, *) warmup; idx = idx + 2
    case ('--steps')
      read(val_str, *) steps; idx = idx + 2
    case ('--threads')
      read(val_str, *) threads_req; idx = idx + 2
    case ('--label')
      label_str = trim(val_str); idx = idx + 2
    case ('--ref-dir')
      ref_dir = trim(val_str); idx = idx + 2
    case ('--omega-line')
      read(val_str, *) omega_line_override; idx = idx + 2
    case ('--check-flux')
      check_flux_flag = 1; idx = idx + 1
    case default
      write(error_unit, '(A)') 'Unknown argument: ' // trim(arg)
      stop 2
    end select
  end do

  select case (trim(solver_name))
  case ('jacobi')
    solver_id = SOLVER_JACOBI
  case ('rbsor')
    solver_id = SOLVER_RBSOR
  case ('linesor')
    solver_id = SOLVER_LINESOR
  case ('mg')
    solver_id = SOLVER_MG
  case ('dst_thomas')
    solver_id = SOLVER_DST_THOMAS
  case ('dst2d')
    solver_id = SOLVER_DST2D
  case default
    write(error_unit, '(A)') 'Unknown solver: ' // trim(solver_name)
    stop 2
  end select

  if (repeats < 0) then
    if (solver_id == SOLVER_JACOBI) then
      repeats = 5
    else
      repeats = 7
    end if
  end if

  if (len_trim(label_str) == 0) then
    write(label_str, '(A,A,I0,A,I0,A,I0)') trim(solver_name), '_E', extrap_flag, '_M', mixed_flag, '_F', flux_flag
  end if

  ! Default optimal thread counts per solver on M4 Max (overrideable via --threads)
  if (threads_req > 0) then
    n_threads = min(threads_req, MAX_T)
  else
    select case (solver_id)
    case (SOLVER_JACOBI)
      n_threads = 8
    case (SOLVER_RBSOR)
      n_threads = 8
    case (SOLVER_LINESOR)
      n_threads = 6
    case (SOLVER_MG)
      n_threads = 6
    case (SOLVER_DST_THOMAS)
      n_threads = 6
    case (SOLVER_DST2D)
      n_threads = 6
    end select
  end if
  call omp_set_num_threads(n_threads)
  call init_partitions(n_threads)
  call init_grid_and_constants(omega_line_override)
  call init_solver_resources(solver_id, mixed_flag, plan_time_ms)

  ! Optional in-process exact flux=0 vs flux=1 equivalence check (reuses identical FFTW plans!)
  if (check_flux_flag == 1) then
    allocate(sv_om(NXM, MYM), sv_ps(NXM, MYM), sv_u(NXM, MYM), sv_v(NXM, MYM))
    call init_flow_state(0)
    call run_simulation(solver_id, extrap_flag, mixed_flag, 0, steps, .false., dummy_res, total_iters, om_idx_f0)
    sv_om = Omega_ab(:,:,om_idx_f0); sv_ps = Psi; sv_u = u_field; sv_v = v_field
    call init_flow_state(1)
    call run_simulation(solver_id, extrap_flag, mixed_flag, 1, steps, .false., dummy_res, total_iters, om_idx_f1)
    fdiff_om = maxval(abs(Omega_ab(:,:,om_idx_f1) - sv_om))
    fdiff_ps = maxval(abs(Psi - sv_ps))
    fdiff_u  = maxval(abs(u_out - sv_u))
    fdiff_v  = maxval(abs(v_out - sv_v))
    fdiff_max = max(max(fdiff_om, fdiff_ps), max(fdiff_u, fdiff_v))
    write(output_unit, '(A,A,A,I0,A,I0,A,A,A,A,A,A,A,A,A,A,A)') &
        '@@FLUX_DIFF {"solver": "', trim(solver_name), '", "extrap": ', extrap_flag, &
        ', "mixed": ', mixed_flag, ', "omega": ', trim(fmt_e6(fdiff_om)), &
        ', "psi": ', trim(fmt_e6(fdiff_ps)), ', "u": ', trim(fmt_e6(fdiff_u)), &
        ', "v": ', trim(fmt_e6(fdiff_v)), ', "max": ', trim(fmt_e6(fdiff_max)), '}'
    flush(output_unit)
    deallocate(sv_om, sv_ps, sv_u, sv_v)
    call destroy_solver_resources()
    stop 0
  end if

  ! Warmup runs (capture exact final_poisson_residual on last warmup run)
  final_res = -1.0_dp
  do rep = 1, warmup
    call init_flow_state(flux_flag)
    call run_simulation(solver_id, extrap_flag, mixed_flag, flux_flag, steps, &
                        (rep == warmup), final_res, total_iters, om_idx)
  end do

  ! Timed repeats (reset flow state outside timer so timing measures pure timestepping)
  allocate(times_ms(repeats), sorted_ms(repeats))
  do rep = 1, repeats
    call init_flow_state(flux_flag)
    t0 = wall_seconds()
    call run_simulation(solver_id, extrap_flag, mixed_flag, flux_flag, steps, &
                        .false., dummy_res, total_iters, om_idx)
    t1 = wall_seconds()
    times_ms(rep) = (t1 - t0) * 1000.0_dp
    saved_refinement_passes = diag_refinement_passes_total

    pct = 100.0_dp * real(rep, dp) / real(repeats, dp)
    write(output_unit, '(A,A,A,I0,A,I0,A,A,A,I0,A,I0,A,A,A)') &
        '@@PROGRESS {"pct": ', trim(fmt_f2(pct)), ', "current": ', rep, ', "total": ', repeats, &
        ', "msg": "', trim(label_str), ' repeat ', rep, '/', repeats, ': ', trim(fmt_f6(times_ms(rep))), ' ms"}'
    flush(output_unit)
  end do

  if (warmup <= 0) then
    call init_flow_state(flux_flag)
    call run_simulation(solver_id, extrap_flag, mixed_flag, flux_flag, steps, &
                        .true., final_res, total_iters, om_idx)
  end if

  ! Compute timing statistics
  sorted_ms = times_ms
  do i = 1, repeats - 1
    do j = i + 1, repeats
      if (sorted_ms(j) < sorted_ms(i)) then
        tmp_val = sorted_ms(i)
        sorted_ms(i) = sorted_ms(j)
        sorted_ms(j) = tmp_val
      end if
    end do
  end do
  if (mod(repeats, 2) == 1) then
    median_ms = sorted_ms((repeats + 1) / 2)
  else
    median_ms = 0.5_dp * (sorted_ms(repeats / 2) + sorted_ms(repeats / 2 + 1))
  end if
  min_ms  = sorted_ms(1)
  max_ms  = sorted_ms(repeats)
  mean_ms = sum(times_ms) / real(repeats, dp)
  var_ms  = sum((times_ms - mean_ms)**2) / real(repeats, dp)
  std_ms  = sqrt(var_ms)

  ! Compare final state with both reference binaries (steps == 20)
  exact_ok = .false.; jac_ok = .false.
  e_om = -1.0_dp; e_ps = -1.0_dp; e_u = -1.0_dp; e_v = -1.0_dp; e_max = -1.0_dp
  j_om = -1.0_dp; j_ps = -1.0_dp; j_u = -1.0_dp; j_v = -1.0_dp; j_max = -1.0_dp
  if (steps == 20) then
    if (len_trim(ref_dir) == 0) then
      inquire(file='build/ref_states/exact_dst_ref.bin', exist=ex)
      if (ex) then
        ref_dir = 'build/ref_states'
      else
        ref_dir = '/Users/thorn/code/computational-flow-dynamics/build/ref_states'
      end if
    end if
    exact_path = trim(ref_dir) // '/exact_dst_ref.bin'
    jac_path   = trim(ref_dir) // '/jacobi_tol1e6_ref.bin'
    if (flux_flag == 1) then
      call compare_with_ref_bin(exact_path, Omega_ab(:,:,om_idx), Psi, u_out, v_out, exact_ok, e_om, e_ps, e_u, e_v, e_max)
      call compare_with_ref_bin(jac_path,   Omega_ab(:,:,om_idx), Psi, u_out, v_out, jac_ok,   j_om, j_ps, j_u, j_v, j_max)
    else
      call compare_with_ref_bin(exact_path, Omega_ab(:,:,om_idx), Psi, u_field, v_field, exact_ok, e_om, e_ps, e_u, e_v, e_max)
      call compare_with_ref_bin(jac_path,   Omega_ab(:,:,om_idx), Psi, u_field, v_field, jac_ok,   j_om, j_ps, j_u, j_v, j_max)
    end if
  end if

  ! Emit final @@RESULT JSON
  write(output_unit, '(A)', advance='no') '@@RESULT {'
  write(output_unit, '(A,A,A)', advance='no') '"label": "', trim(label_str), '", '
  write(output_unit, '(A)', advance='no') '"language": "fortran", "phase": "numerical", '
  write(output_unit, '(A,A,A,I0,A,I0,A,I0,A)', advance='no') &
      '"flags": {"solver": "', trim(solver_name), '", "N1_extrap": ', extrap_flag, &
      ', "N2_mixed_fp32": ', mixed_flag, ', "N3_flux_fuse": ', flux_flag, '}, '
  write(output_unit, '(A,I0,A,I0,A,I0,A,I0,A)', advance='no') &
      '"steps": ', steps, ', "repeats": ', repeats, ', "warmup": ', warmup, ', "threads": ', n_threads, ', '
  write(output_unit, '(A)', advance='no') '"times_ms": ['
  do rep = 1, repeats
    if (rep > 1) write(output_unit, '(A)', advance='no') ', '
    write(output_unit, '(A)', advance='no') trim(fmt_f6(times_ms(rep)))
  end do
  write(output_unit, '(A)', advance='no') '], '
  write(output_unit, '(A,A,A,A,A,A,A,A,A,A,A,A,A)', advance='no') &
      '"median_ms": ', trim(fmt_f6(median_ms)), ', "mean_ms": ', trim(fmt_f6(mean_ms)), &
      ', "min_ms": ', trim(fmt_f6(min_ms)), ', "max_ms": ', trim(fmt_f6(max_ms)), &
      ', "std_ms": ', trim(fmt_f6(std_ms)), ', "ms_per_step": ', trim(fmt_f6(median_ms / real(steps, dp))), ', '
  write(output_unit, '(A,I0,A,A,A)', advance='no') &
      '"psi_iterations_total": ', total_iters, ', "psi_iterations_per_step": ', &
      trim(fmt_f6(real(total_iters, dp) / real(steps, dp))), ', '
  write(output_unit, '(A,A,A)', advance='no') '"final_poisson_residual": ', trim(fmt_e6(final_res)), ', '
  write(output_unit, '(A,A,A)', advance='no') '"max_err_vs_exact_ref": ', trim(fmt_e6(e_max)), ', '
  write(output_unit, '(A,A,A,A,A,A,A,A,A)', advance='no') &
      '"err_vs_exact_ref": {"omega": ', trim(fmt_e6(e_om)), ', "psi": ', trim(fmt_e6(e_ps)), &
      ', "u": ', trim(fmt_e6(e_u)), ', "v": ', trim(fmt_e6(e_v)), '}, '
  write(output_unit, '(A,A,A)', advance='no') '"max_err_vs_jacobi_ref": ', trim(fmt_e6(j_max)), ', '
  write(output_unit, '(A,A,A,A,A,A,A,A,A)', advance='no') &
      '"err_vs_jacobi_ref": {"omega": ', trim(fmt_e6(j_om)), ', "psi": ', trim(fmt_e6(j_ps)), &
      ', "u": ', trim(fmt_e6(j_u)), ', "v": ', trim(fmt_e6(j_v)), '}, '
  write(output_unit, '(A,A,A,A,A,A,A,I0,A)', advance='no') &
      '"extra": {"plan_time_ms": ', trim(fmt_f6(plan_time_ms)), &
      ', "omega_rbsor": ', trim(fmt_f6(omega_rbsor)), &
      ', "omega_linesor": ', trim(fmt_f6(omega_linesor)), &
      ', "mixed_refinement_passes_total": ', saved_refinement_passes, ', '
  if (exact_ok .and. jac_ok) then
    write(output_unit, '(A)') '"ref_loaded": true}}'
  else
    write(output_unit, '(A)') '"ref_loaded": false}}'
  end if
  flush(output_unit)

  call destroy_solver_resources()
end program pfi_num
