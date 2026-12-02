! General-grid high-speed Fortran 2008 + FFTW3 DST-Thomas (exact FP64) PFI solver
! for Morris & Rusak (JFM 2013) high-resolution replication & 1M-step spectral runs.
! Optimizations:
!   - Direct exact FP64 1D batched X-DST + SIMD Y-Thomas (machine-precision ~1e-11 residual)
!   - Double-buffered Om(:,:,1:2) ping-pong (zero full-grid copy per step)
!   - Persistent single OpenMP parallel region + C11 atomic spin-barrier (zero libgomp mutex wait)
!   - Fused vorticity transport + RHS build + boundary fold before per-thread X-DST

module jfm_fftw
  use iso_c_binding
  implicit none
  integer(c_int), parameter :: FFTW_RODFT00 = 7
  integer(c_int), parameter :: FFTW_MEASURE = 0

  interface
    type(c_ptr) function fftw_plan_many_r2r(rank, n, howmany, in_arr, inembed, istride, idist, &
        out_arr, onembed, ostride, odist, kind, flags) bind(C, name='fftw_plan_many_r2r')
      import :: c_ptr, c_int, c_double
      integer(c_int), value :: rank, howmany, istride, idist, ostride, odist, flags
      integer(c_int), intent(in) :: n(*), kind(*)
      type(c_ptr), value :: inembed, onembed
      real(c_double), intent(inout) :: in_arr(*), out_arr(*)
    end function fftw_plan_many_r2r

    subroutine fftw_execute_r2r(plan, in_arr, out_arr) bind(C, name='fftw_execute_r2r')
      import :: c_ptr, c_double
      type(c_ptr), value :: plan
      real(c_double), intent(inout) :: in_arr(*), out_arr(*)
    end subroutine fftw_execute_r2r

    subroutine fftw_destroy_plan(plan) bind(C, name='fftw_destroy_plan')
      import :: c_ptr
      type(c_ptr), value :: plan
    end subroutine fftw_destroy_plan

    subroutine spin_barrier_reset() bind(C, name='spin_barrier_reset')
    end subroutine spin_barrier_reset

    subroutine spin_barrier_wait(nthreads, local_sense) bind(C, name='spin_barrier_wait')
      import :: c_int
      integer(c_int), value :: nthreads
      integer(c_int), intent(inout) :: local_sense
    end subroutine spin_barrier_wait
  end interface
end module jfm_fftw

program pfi_jfm
  use iso_fortran_env, only: dp => real64, i64 => int64
  use iso_c_binding
  use omp_lib
  use jfm_fftw
  implicit none

  ! CLI parameters
  integer :: Nx = 199, My = 399, IBL = 20, steps = 50000, nthreads = 4
  integer :: check_stride = 2000, avg_start = 0, probe_stride = 1
  real(dp) :: Re = 700.0_dp, A_circ = 1.5_dp, dt = 0.0006_dp, steady_tol = 0.0_dp
  real(dp) :: probe_mu = 6.0_dp, probe_eta = 1.025_dp
  character(len=512) :: in_state = '', out_state = '', avg_out = '', probe_out = ''

  ! Grid & constants
  real(dp), parameter :: XMIN = -20.0_dp, XMAX = 20.0_dp, YMIN = 1.0_dp, YMAX = 11.0_dp
  real(dp), parameter :: PI = 3.1415926535897932384626433832795_dp
  integer :: NXM, MYM, i, j, k, step, completed, avg_count
  integer :: i_probe, j_probe, n_probe_pts, p_idx
  integer :: cur_idx, nxt_idx, final_idx
  real(dp) :: dx, dy, dx2, dy2, dxx, dyy, kappa2, inv_2dyy, inv_dy2, inv_dx2
  real(dp) :: cx2, cy2, alphaX, alphaY, alpha, scale_dst
  real(dp) :: om_tol, psi_tol, x0_c, xn_c, y_top_m1, ym1, xp_c, idm, idm2, om_val
  integer(i64) :: t0, t1, crate
  real(dp) :: elapsed_s
  logical :: do_avg, do_probe, stop_flag, check_now, avg_now

  ! Fields: Om(:,:,1:2) double-buffered for zero-copy ping-pong
  real(dp), allocatable :: x(:), y(:), DM(:,:), DM2(:,:), inv_DM(:,:), inv_DM2(:,:), dxx_DM2(:,:)
  real(dp), allocatable :: Om(:,:,:), Ps(:,:), Ps0(:,:), u(:,:), v(:,:)
  real(dp), allocatable :: u_avg(:,:), v_avg(:,:), Ps_avg(:,:), Om_avg(:,:)
  real(dp), allocatable :: top_psi(:), top_u(:), top_v(:)
  real(dp), allocatable :: left_psi(:), left_u(:), left_v(:), right_psi(:), right_u(:), right_v(:)
  real(dp), allocatable :: buf(:,:), inv_d(:,:), mult(:,:), lam_x(:), probe_series(:)
  real(dp), allocatable :: thr_om_tol(:), thr_psi_tol(:)

  ! Per-thread batched 1D FFTW plans along contiguous i = 1..Nx
  type(c_ptr), allocatable :: plans(:)
  integer, allocatable :: j_lo(:), j_hi(:), k_lo(:), k_hi(:)
  integer :: tid, nt, chunk, rem, j0, j1, k0, k1, n_arr(1), kind_arr(1), howmany_t
  integer(c_int) :: nt_c, lsense
  real(dp) :: loc_om, loc_ps

  call parse_cli()
  call omp_set_num_threads(nthreads)

  NXM = Nx + 2
  MYM = My + 2
  do_avg = (len_trim(avg_out) > 0)
  do_probe = (len_trim(probe_out) > 0)

  allocate(x(NXM), y(MYM))
  allocate(DM(NXM, MYM), DM2(NXM, MYM), inv_DM(NXM, MYM), inv_DM2(NXM, MYM), dxx_DM2(NXM, MYM))
  allocate(Om(NXM, MYM, 2), Ps(NXM, MYM), Ps0(NXM, MYM), u(NXM, MYM), v(NXM, MYM))
  allocate(top_psi(NXM), top_u(NXM), top_v(NXM))
  allocate(left_psi(MYM), left_u(MYM), left_v(MYM), right_psi(MYM), right_u(MYM), right_v(MYM))
  allocate(buf(Nx, My), inv_d(Nx, My), mult(Nx, My), lam_x(Nx))

  ! Grid generation matching Fortran LINSPACE exactly
  dx = abs(XMAX - XMIN) / real(NXM - 1, dp)
  x(1) = XMIN; x(NXM) = XMAX
  do i = 2, NXM - 1
    x(i) = XMIN + dx * real(i - 1, dp)
  end do
  dy = abs(YMAX - YMIN) / real(MYM - 1, dp)
  y(1) = YMIN; y(MYM) = YMAX
  do j = 2, MYM - 1
    y(j) = YMIN + dy * real(j - 1, dp)
  end do

  dx2 = 2.0_dp * dx; dxx = dx * dx
  dy2 = 2.0_dp * dy; dyy = dy * dy
  inv_2dyy = 1.0_dp / (2.0_dp * dyy)
  inv_dy2 = 1.0_dp / dy2
  inv_dx2 = 1.0_dp / dx2
  kappa2 = (dx / dy) ** 2
  cx2 = 0.5_dp * dt / dx
  cy2 = 0.5_dp * dt / dy
  alphaX = dt / (dxx * Re)
  alphaY = dt / (dyy * Re)
  alpha = 2.0_dp * alphaX + 2.0_dp * alphaY

  do j = 1, MYM
    do i = 1, NXM
      DM2(i, j) = x(i) * x(i) + y(j) * y(j)
      DM(i, j) = sqrt(DM2(i, j))
      inv_DM(i, j) = 1.0_dp / DM(i, j)
      inv_DM2(i, j) = 1.0_dp / DM2(i, j)
      dxx_DM2(i, j) = dxx * DM2(i, j)
    end do
  end do

  ! Precompute analytical far-field boundary arrays
  y_top_m1 = y(MYM) - 1.0_dp
  do i = 1, NXM
    xp_c = x(i) + A_circ
    top_psi(i) = xp_c * y_top_m1
    top_u(i) = xp_c * inv_DM(i, MYM)
    top_v(i) = -y_top_m1 * inv_DM(i, MYM)
  end do
  x0_c = x(1) + A_circ
  xn_c = x(NXM) + A_circ
  do j = 1, MYM
    ym1 = y(j) - 1.0_dp
    left_psi(j) = x0_c * ym1
    left_u(j) = x0_c * inv_DM(1, j)
    left_v(j) = -ym1 * inv_DM(1, j)
    right_psi(j) = xn_c * ym1
    right_u(j) = xn_c * inv_DM(NXM, j)
    right_v(j) = -ym1 * inv_DM(NXM, j)
  end do

  ! Initialize or load checkpoint state into slot 1
  if (len_trim(in_state) > 0) then
    open(unit=11, file=trim(in_state), access='stream', form='unformatted', status='old')
    read(11) Om(:, :, 1)
    read(11) Ps
    read(11) u
    read(11) v
    close(11)
    Om(:, MYM, 1) = 0.0_dp
    Ps(:, MYM) = top_psi(:)
    u(:, MYM)  = top_u(:)
    v(:, MYM)  = top_v(:)
    do j = IBL + 1, My + 1
      Om(1, j, 1) = 0.0_dp; Ps(1, j) = left_psi(j); u(1, j) = left_u(j); v(1, j) = left_v(j)
      Om(NXM, j, 1) = 0.0_dp; Ps(NXM, j) = right_psi(j); u(NXM, j) = right_u(j); v(NXM, j) = right_v(j)
    end do
  else
    Om(:, :, 1) = 0.0_dp
    u = 0.0_dp
    do j = 1, MYM
      ym1 = y(j) - 1.0_dp
      do i = 1, NXM
        v(i, j) = -ym1 * inv_DM(i, j)
        Ps(i, j) = (x(i) + A_circ) * ym1
        if (j >= 2) u(i, j) = (x(i) + A_circ) * inv_DM(i, j)
      end do
    end do
    do i = 1, NXM
      Om(i, 1, 1) = (7.0_dp * Ps(i, 1) - 8.0_dp * Ps(i, 2) + Ps(i, 3)) * inv_2dyy * inv_DM2(i, 1)
    end do
  end if
  Om(:, :, 2) = Om(:, :, 1)
  Ps0 = Ps

  ! Precompute exact -4*sin^2 eigenvalues along x and Thomas LU factors along y
  do k = 1, Nx
    lam_x(k) = -4.0_dp * sin(0.5_dp * PI * real(k, dp) / real(Nx + 1, dp)) ** 2
  end do
  scale_dst = 1.0_dp / (2.0_dp * real(Nx + 1, dp))
  do k = 1, Nx
    inv_d(k, 1) = 1.0_dp / (lam_x(k) - 2.0_dp * kappa2)
    mult(k, 1) = 0.0_dp
  end do
  do j = 2, My
    do k = 1, Nx
      mult(k, j) = kappa2 * inv_d(k, j - 1)
      inv_d(k, j) = 1.0_dp / ((lam_x(k) - 2.0_dp * kappa2) - kappa2 * mult(k, j))
    end do
  end do

  ! Partition threads for per-thread batched 1D X-DST and Thomas along Y
  nt = nthreads
  nt_c = int(nt, c_int)
  allocate(plans(0:nt-1), j_lo(0:nt-1), j_hi(0:nt-1), k_lo(0:nt-1), k_hi(0:nt-1))
  allocate(thr_om_tol(0:nt-1), thr_psi_tol(0:nt-1))
  n_arr(1) = Nx
  kind_arr(1) = FFTW_RODFT00
  buf = 0.0_dp
  do tid = 0, nt - 1
    chunk = My / nt; rem = mod(My, nt)
    j_lo(tid) = 1 + tid * chunk + min(tid, rem)
    j_hi(tid) = j_lo(tid) + chunk - 1 + merge(1, 0, tid < rem)
    howmany_t = j_hi(tid) - j_lo(tid) + 1
    if (howmany_t > 0) then
      plans(tid) = fftw_plan_many_r2r(1_c_int, n_arr, int(howmany_t, c_int), &
          buf(1, j_lo(tid)), c_null_ptr, 1_c_int, int(Nx, c_int), &
          buf(1, j_lo(tid)), c_null_ptr, 1_c_int, int(Nx, c_int), &
          kind_arr, FFTW_MEASURE)
    else
      plans(tid) = c_null_ptr
    end if
    chunk = Nx / nt; rem = mod(Nx, nt)
    k_lo(tid) = 1 + tid * chunk + min(tid, rem)
    k_hi(tid) = k_lo(tid) + chunk - 1 + merge(1, 0, tid < rem)
  end do

  if (do_avg) then
    allocate(Om_avg(NXM, MYM), Ps_avg(NXM, MYM), u_avg(NXM, MYM), v_avg(NXM, MYM))
    Om_avg = 0.0_dp; Ps_avg = 0.0_dp; u_avg = 0.0_dp; v_avg = 0.0_dp
  end if
  avg_count = 0

  i_probe = nint((probe_mu - XMIN) / dx) + 1
  j_probe = nint((probe_eta - YMIN) / dy) + 1
  if (do_probe) then
    n_probe_pts = steps / probe_stride + 1
    allocate(probe_series(n_probe_pts))
  end if
  p_idx = 0

  om_tol = 1.0_dp
  psi_tol = 1.0_dp
  completed = 0
  final_idx = 1
  stop_flag = .false.
  call spin_barrier_reset()

  call system_clock(t0, crate)

  !$omp parallel num_threads(nt) default(shared) &
  !$omp private(tid, lsense, j0, j1, k0, k1, step, cur_idx, nxt_idx, i, j, k, &
  !$omp         idm, idm2, om_val, check_now, avg_now, loc_om, loc_ps)
  tid = omp_get_thread_num()
  lsense = 0_c_int
  j0 = j_lo(tid); j1 = j_hi(tid)
  k0 = k_lo(tid); k1 = k_hi(tid)
  cur_idx = 1
  nxt_idx = 2

  do step = 1, steps
    check_now = (check_stride > 0 .and. (mod(step, check_stride) == 0 .or. step == steps))
    avg_now = (do_avg .and. step > avg_start .and. mod(step - avg_start, 100) == 0)

    ! 1. Snapshot Ps0 only on check steps
    if (check_now) then
      if (j0 <= j1) then
        do j = j0 + 1, j1 + 1
          do i = 1, NXM
            Ps0(i, j) = Ps(i, j)
          end do
        end do
      end if
      if (tid == 0) then
        Ps0(:, 1) = Ps(:, 1)
        Ps0(:, MYM) = Ps(:, MYM)
      end if
    end if

    ! 2. Fused Vorticity FTCS + RHS build + Dirichlet fold + per-thread forward X-DST
    !    (No barrier needed before X-DST since each thread owns identical row slice j0..j1!)
    if (j0 <= j1) then
      do j = j0 + 1, j1 + 1
        !$omp simd private(idm2, om_val)
        do i = 2, Nx + 1
          idm2 = inv_DM2(i, j)
          om_val = Om(i, j, cur_idx) * (1.0_dp - alpha * idm2) + ( &
              Om(i+1, j, cur_idx) * (-cx2 * u(i+1, j) * DM(i+1, j) + alphaX) + &
              Om(i-1, j, cur_idx) * ( cx2 * u(i-1, j) * DM(i-1, j) + alphaX) + &
              Om(i, j+1, cur_idx) * (-cy2 * v(i, j+1) * DM(i, j+1) + alphaY) + &
              Om(i, j-1, cur_idx) * ( cy2 * v(i, j-1) * DM(i, j-1) + alphaY) ) * idm2
          Om(i, j, nxt_idx) = om_val
          buf(i - 1, j - 1) = -dxx_DM2(i, j) * om_val
        end do
        buf(1,  j - 1) = buf(1,  j - 1) - Ps(1,   j)
        buf(Nx, j - 1) = buf(Nx, j - 1) - Ps(NXM, j)
        if (j == 2) then
          !$omp simd
          do i = 1, Nx
            buf(i, 1) = buf(i, 1) - kappa2 * Ps(i + 1, 1)
          end do
        end if
        if (j == My + 1) then
          !$omp simd
          do i = 1, Nx
            buf(i, My) = buf(i, My) - kappa2 * Ps(i + 1, MYM)
          end do
        end if
      end do
      call fftw_execute_r2r(plans(tid), buf(1, j0), buf(1, j0))
    end if
    call spin_barrier_wait(nt_c, lsense)

    ! 3. SIMD Thomas tridiagonal solve along Y (contiguous along k = k0..k1)
    if (k0 <= k1) then
      do j = 2, My
        !$omp simd
        do k = k0, k1
          buf(k, j) = buf(k, j) - mult(k, j) * buf(k, j - 1)
        end do
      end do
      !$omp simd
      do k = k0, k1
        buf(k, My) = buf(k, My) * inv_d(k, My)
      end do
      do j = My - 1, 1, -1
        !$omp simd
        do k = k0, k1
          buf(k, j) = (buf(k, j) - kappa2 * buf(k, j + 1)) * inv_d(k, j)
        end do
      end do
      do j = 1, My
        !$omp simd
        do k = k0, k1
          buf(k, j) = buf(k, j) * scale_dst
        end do
      end do
    end if
    call spin_barrier_wait(nt_c, lsense)

    ! 4. Inverse X-DST + scatter Ps interior
    if (j0 <= j1) then
      call fftw_execute_r2r(plans(tid), buf(1, j0), buf(1, j0))
      do j = j0, j1
        !$omp simd
        do k = 1, Nx
          Ps(k + 1, j + 1) = buf(k, j)
        end do
      end do
    end if
    call spin_barrier_wait(nt_c, lsense)

    ! 5. Boundary conditions (single thread: ~1200 elems -> ~1.5 us)
    if (tid == 0) then
      do i = 1, NXM
        Ps(i, 1) = 0.0_dp
        Om(i, 1, nxt_idx) = (-8.0_dp * Ps(i, 2) + Ps(i, 3)) * inv_2dyy * inv_DM2(i, 1)
        u(i, 1)  = 0.0_dp
        v(i, 1)  = 0.0_dp

        Om(i, MYM, nxt_idx) = 0.0_dp
        Ps(i, MYM) = top_psi(i)
        u(i, MYM)  = top_u(i)
        v(i, MYM)  = top_v(i)
      end do
      do j = 2, IBL
        Om(1, j, nxt_idx)   = Om(2, j, nxt_idx);    Ps(1, j)   = Ps(2, j)
        u(1, j)             = u(2, j);              v(1, j)    = v(2, j)
        Om(NXM, j, nxt_idx) = Om(Nx+1, j, nxt_idx); Ps(NXM, j) = Ps(Nx+1, j)
        u(NXM, j)           = u(Nx+1, j);           v(NXM, j)  = v(Nx+1, j)
      end do
      do j = IBL + 1, My + 1
        Om(1, j, nxt_idx)   = 0.0_dp; Ps(1, j)   = left_psi(j);  u(1, j)   = left_u(j);  v(1, j)   = left_v(j)
        Om(NXM, j, nxt_idx) = 0.0_dp; Ps(NXM, j) = right_psi(j); u(NXM, j) = right_u(j); v(NXM, j) = right_v(j)
      end do
    end if
    call spin_barrier_wait(nt_c, lsense)

    ! 6. Interior velocities (+ optional average & convergence check)
    if (j0 <= j1) then
      do j = j0 + 1, j1 + 1
        !$omp simd private(idm)
        do i = 2, Nx + 1
          idm = inv_DM(i, j)
          u(i, j) = (Ps(i, j+1) - Ps(i, j-1)) * inv_dy2 * idm
          v(i, j) = -(Ps(i+1, j) - Ps(i-1, j)) * inv_dx2 * idm
        end do
      end do
      if (avg_now) then
        do j = j0 + 1, j1 + 1
          !$omp simd
          do i = 1, NXM
            Om_avg(i, j) = Om_avg(i, j) + Om(i, j, nxt_idx)
            Ps_avg(i, j) = Ps_avg(i, j) + Ps(i, j)
            u_avg(i, j)  = u_avg(i, j)  + u(i, j)
            v_avg(i, j)  = v_avg(i, j)  + v(i, j)
          end do
        end do
      end if
      if (check_now) then
        loc_om = 0.0_dp
        loc_ps = 0.0_dp
        do j = j0 + 1, j1 + 1
          do i = 1, NXM
            loc_om = max(loc_om, abs(Om(i, j, nxt_idx) - Om(i, j, cur_idx)))
            loc_ps = max(loc_ps, abs(Ps(i, j) - Ps0(i, j)))
          end do
        end do
        thr_om_tol(tid) = loc_om
        thr_psi_tol(tid) = loc_ps
      end if
    else if (check_now) then
      thr_om_tol(tid) = 0.0_dp
      thr_psi_tol(tid) = 0.0_dp
    end if
    if (tid == 0 .and. avg_now) then
      avg_count = avg_count + 1
      Om_avg(:, 1) = Om_avg(:, 1) + Om(:, 1, nxt_idx)
      Ps_avg(:, 1) = Ps_avg(:, 1) + Ps(:, 1)
      u_avg(:, 1)  = u_avg(:, 1)  + u(:, 1)
      v_avg(:, 1)  = v_avg(:, 1)  + v(:, 1)
      Om_avg(:, MYM) = Om_avg(:, MYM) + Om(:, MYM, nxt_idx)
      Ps_avg(:, MYM) = Ps_avg(:, MYM) + Ps(:, MYM)
      u_avg(:, MYM)  = u_avg(:, MYM)  + u(:, MYM)
      v_avg(:, MYM)  = v_avg(:, MYM)  + v(:, MYM)
    end if
    call spin_barrier_wait(nt_c, lsense)

    if (tid == 0) then
      completed = step
      final_idx = nxt_idx
      if (do_probe .and. mod(step - 1, probe_stride) == 0) then
        p_idx = p_idx + 1
        if (p_idx <= size(probe_series)) probe_series(p_idx) = u(i_probe, j_probe)
      end if
      if (check_now) then
        om_tol = max(maxval(abs(Om(:, 1, nxt_idx) - Om(:, 1, cur_idx))), &
                     maxval(abs(Om(:, MYM, nxt_idx) - Om(:, MYM, cur_idx))))
        psi_tol = max(maxval(abs(Ps(:, 1) - Ps0(:, 1))), &
                      maxval(abs(Ps(:, MYM) - Ps0(:, MYM))))
        do k = 0, nt - 1
          om_tol = max(om_tol, thr_om_tol(k))
          psi_tol = max(psi_tol, thr_psi_tol(k))
        end do
        if (steady_tol > 0.0_dp .and. om_tol < steady_tol .and. psi_tol < steady_tol) then
          stop_flag = .true.
        end if
      end if
    end if

    if (check_now) then
      call spin_barrier_wait(nt_c, lsense)
      if (stop_flag) exit
    end if

    cur_idx = nxt_idx
    nxt_idx = 3 - cur_idx
  end do
  !$omp end parallel

  call system_clock(t1)
  elapsed_s = real(t1 - t0, dp) / real(crate, dp)

  ! Write outputs
  if (len_trim(out_state) > 0) then
    open(unit=12, file=trim(out_state), access='stream', form='unformatted', status='replace')
    write(12) Om(:, :, final_idx)
    write(12) Ps
    write(12) u
    write(12) v
    close(12)
  end if

  if (do_avg .and. avg_count > 0) then
    Om_avg = Om_avg / real(avg_count, dp)
    Ps_avg = Ps_avg / real(avg_count, dp)
    u_avg  = u_avg  / real(avg_count, dp)
    v_avg  = v_avg  / real(avg_count, dp)
    open(unit=13, file=trim(avg_out), access='stream', form='unformatted', status='replace')
    write(13) Om_avg
    write(13) Ps_avg
    write(13) u_avg
    write(13) v_avg
    close(13)
  end if

  if (do_probe .and. p_idx > 0) then
    open(unit=14, file=trim(probe_out), access='stream', form='unformatted', status='replace')
    write(14) probe_series(1:p_idx)
    close(14)
  end if

  write(*,'(A,I0,A,I0,A,ES14.6,A,ES14.6,A,I0,A,ES14.6,A,ES14.6,A,ES14.6,A,I0,A,I0,A)') &
      '{"nx":', Nx, ',"my":', My, ',"re":', Re, ',"a":', A_circ, &
      ',"steps":', completed, ',"elapsed_s":', elapsed_s, &
      ',"om_tol":', om_tol, ',"psi_tol":', psi_tol, &
      ',"avg_count":', avg_count, ',"probe_count":', p_idx, '}'

  do tid = 0, nt - 1
    if (c_associated(plans(tid))) call fftw_destroy_plan(plans(tid))
  end do

contains
  subroutine parse_cli()
    integer :: argc, idx
    character(len=512) :: arg, val
    argc = command_argument_count()
    idx = 1
    do while (idx <= argc)
      call get_command_argument(idx, arg)
      if (idx + 1 <= argc) then
        call get_command_argument(idx + 1, val)
        select case (trim(arg))
        case ('--nx');           read(val, *) Nx;           idx = idx + 2
        case ('--my');           read(val, *) My;           idx = idx + 2
        case ('--re');           read(val, *) Re;           idx = idx + 2
        case ('--a');            read(val, *) A_circ;       idx = idx + 2
        case ('--dt');           read(val, *) dt;           idx = idx + 2
        case ('--ibl');          read(val, *) IBL;          idx = idx + 2
        case ('--steps');        read(val, *) steps;        idx = idx + 2
        case ('--threads');      read(val, *) nthreads;     idx = idx + 2
        case ('--check-stride'); read(val, *) check_stride; idx = idx + 2
        case ('--steady-tol');   read(val, *) steady_tol;   idx = idx + 2
        case ('--avg-start');    read(val, *) avg_start;    idx = idx + 2
        case ('--probe-stride'); read(val, *) probe_stride; idx = idx + 2
        case ('--probe-mu');     read(val, *) probe_mu;     idx = idx + 2
        case ('--probe-eta');    read(val, *) probe_eta;    idx = idx + 2
        case ('--in-state');     in_state = trim(val);      idx = idx + 2
        case ('--out-state');    out_state = trim(val);     idx = idx + 2
        case ('--avg-out');      avg_out = trim(val);       idx = idx + 2
        case ('--probe-out');    probe_out = trim(val);     idx = idx + 2
        case default;            idx = idx + 1
        end select
      else
        idx = idx + 1
      end if
    end do
  end subroutine parse_cli
end program pfi_jfm
