! ============================================================================
! Phase 1 Fortran Standard Code Optimization Suite (F1-F5, 2^5 = 32 variants)
!
! Solves the exact same parabolic-flow vorticity-streamfunction Jacobi
! equations as FortranExperiments/PFI95OMPL_fast.f90 under 5 orthogonal
! compile-time optimization flags:
!   -DF1_LOOP_ORDER   : Column-major loop order, inline U/V, remove inner-loop
!                       minval/maxval tracking
!   -DF2_PRECOMP_ALG  : Precomputed reciprocal tables, Jacobi RHS, and jet wall
!                       primitives (algebraic strength reduction)
!   -DF3_PINGPONG     : Zero-copy double buffering (pointer ping-pong) +
!                       branchless max reduction
!   -DF4_OPENMP       : Hoisted race-free OpenMP with reduction(max:) and SIMD
!   -DF5_COMPILER     : Aggressive native compiler flags (recorded in metadata)
! ============================================================================

program pfi_std
    use iso_fortran_env, only: real64, int64, output_unit
#ifdef F4_OPENMP
    use omp_lib, only: omp_get_max_threads, omp_get_num_threads, omp_get_thread_num
#endif
    implicit none

    ! Canonical benchmark parameters (matching opt_suite/spec.py)
    integer, parameter :: NX = 199
    integer, parameter :: MY = 399
    integer, parameter :: NX2 = NX + 2
    integer, parameter :: MY2 = MY + 2
    integer, parameter :: IBL = 20
    integer, parameter :: IA = 120
    integer, parameter :: IB = 130

    ! 128-byte cache-line padding for Apple Silicon (prevent false sharing)
    integer, parameter :: PAD_INT = 32
    integer, parameter :: PAD_DBL = 16

    real(real64), parameter :: XMIN = -20.0d0
    real(real64), parameter :: XMAX = 20.0d0
    real(real64), parameter :: YMIN = 1.0d0
    real(real64), parameter :: YMAX = 11.0d0
    real(real64), parameter :: PI = 3.14159265358979d0
    real(real64), parameter :: RE = 1600.0d0
    real(real64), parameter :: CIRC_A = 1.5d0
    real(real64), parameter :: DT = 0.001d0
    real(real64), parameter :: TOL = 1.0d-6
    real(real64), parameter :: C0 = 0.01d0
    real(real64), parameter :: FREQ = 0.06d0

    ! Compile-time flag indicators
#ifdef F1_LOOP_ORDER
    integer, parameter :: FLAG_F1 = 1
#else
    integer, parameter :: FLAG_F1 = 0
#endif
#ifdef F2_PRECOMP_ALG
    integer, parameter :: FLAG_F2 = 1
#else
    integer, parameter :: FLAG_F2 = 0
#endif
#ifdef F3_PINGPONG
    integer, parameter :: FLAG_F3 = 1
#else
    integer, parameter :: FLAG_F3 = 0
#endif
#ifdef F4_OPENMP
    integer, parameter :: FLAG_F4 = 1
#else
    integer, parameter :: FLAG_F4 = 0
#endif
#ifdef F5_COMPILER
    integer, parameter :: FLAG_F5 = 1
#else
    integer, parameter :: FLAG_F5 = 0
#endif

    ! CLI options
    integer :: repeats, warmup, steps
    character(len=512) :: jacobi_ref_path, exact_ref_path, label_str
    character(len=256) :: compiler_flags_str

    ! Grid and constants
    real(real64) :: dx, dx2, dxx, dy, dy2, dyy
    real(real64) :: kappa2, kappaA, cx, cx2, cy, cy2
    real(real64) :: alphaX, alphaY, alpha, amewa
    real(real64) :: c_x, c_y, c_rhs
    real(real64), allocatable :: x(:), y(:)
    real(real64), allocatable :: DM(:,:), DM2(:,:)
#ifdef F2_PRECOMP_ALG
    real(real64), allocatable :: inv_DM(:,:), inv_DM2(:,:)
    real(real64), allocatable :: inv_dy2_DM(:,:), inv_dx2_DM(:,:)
    real(real64), allocatable :: RHS(:,:)
    real(real64), allocatable :: jet_prim(:), sqrt_x2_p1(:)
    real(real64), allocatable :: upper_psi(:), upper_u(:), upper_v(:)
    real(real64), allocatable :: left_psi(:), left_u(:), left_v(:)
    real(real64), allocatable :: right_psi(:), right_u(:), right_v(:)
    real(real64), allocatable :: inv_2dyy_d6(:), inv_2dx_d6(:)
#endif

    ! Flow fields
    real(real64), allocatable, target :: Psi(:,:), PsiB(:,:)
    real(real64), allocatable :: Omega(:,:), Omega0(:,:), Psi0_step(:,:)
    real(real64), allocatable :: u(:,:), v(:,:)
#ifndef F3_PINGPONG
    real(real64), allocatable :: Psi0_jac(:,:)
#endif
#ifdef F4_OPENMP
    real(real64), allocatable :: thread_max(:,:,:)
#endif

    ! Reference fields for verification
    real(real64), allocatable :: ref_omega(:,:), ref_psi(:,:), ref_u(:,:), ref_v(:,:)

    ! Timing and statistics
    integer(int64) :: clk_rate, t0, t1, t_paused
    real(real64), allocatable :: run_times(:), sorted_times(:)
    real(real64) :: elapsed, median_s, min_s, mean_s, sec_per_step
    real(real64) :: final_poisson_res
    real(real64) :: j_err_om, j_err_ps, j_err_u, j_err_v, max_err_jacobi
    real(real64) :: e_err_om, e_err_ps, e_err_u, e_err_v, max_err_exact
    real(real64) :: sink_val
    integer :: r, psi_iters_total, nthreads
    logical :: ok_j, ok_e

    ! Parse CLI arguments
    repeats = 5
    warmup = 1
    steps = 20
    jacobi_ref_path = 'build/ref_states/jacobi_tol1e6_ref.bin'
    exact_ref_path = 'build/ref_states/exact_dst_ref.bin'
    write(label_str, '(A,I1,I1,I1,I1,I1)') 'F_std_', FLAG_F1, FLAG_F2, FLAG_F3, FLAG_F4, FLAG_F5
    call parse_cli(repeats, warmup, steps, jacobi_ref_path, exact_ref_path, label_str)

    ! Record compiler flags string matching build_all.py
#ifdef F5_COMPILER
#ifdef F4_OPENMP
    compiler_flags_str = '-O3 -mcpu=native -flto -funroll-loops -fno-math-errno -fno-trapping-math -ffp-contract=fast -ffree-line-length-none -fopenmp'
#else
    compiler_flags_str = '-O3 -mcpu=native -flto -funroll-loops -fno-math-errno -fno-trapping-math -ffp-contract=fast -ffree-line-length-none'
#endif
#else
#ifdef F4_OPENMP
    compiler_flags_str = '-O2 -ffree-line-length-none -fopenmp'
#else
    compiler_flags_str = '-O2 -ffree-line-length-none'
#endif
#endif

#ifdef F4_OPENMP
    nthreads = omp_get_max_threads()
#else
    nthreads = 1
#endif

    ! Allocate arrays
    allocate(x(NX2), y(MY2))
    allocate(DM(NX2, MY2), DM2(NX2, MY2))
    allocate(Omega(NX2, MY2), Omega0(NX2, MY2))
    allocate(Psi(NX2, MY2), PsiB(NX2, MY2), Psi0_step(NX2, MY2))
    allocate(u(NX2, MY2), v(NX2, MY2))
#ifndef F3_PINGPONG
    allocate(Psi0_jac(NX2, MY2))
#endif
#ifdef F4_OPENMP
    allocate(thread_max(PAD_DBL, 0:max(nthreads, 1)-1, 0:1))
    thread_max = 0.0d0
#endif
#ifdef F2_PRECOMP_ALG
    allocate(inv_DM(NX2, MY2), inv_DM2(NX2, MY2))
    allocate(inv_dy2_DM(NX2, MY2), inv_dx2_DM(NX2, MY2))
    allocate(RHS(NX2, MY2))
    allocate(jet_prim(NX2), sqrt_x2_p1(NX2))
    allocate(upper_psi(NX2), upper_u(NX2), upper_v(NX2))
    allocate(left_psi(MY2), left_u(MY2), left_v(MY2))
    allocate(right_psi(MY2), right_u(MY2), right_v(MY2))
    allocate(inv_2dyy_d6(NX2), inv_2dx_d6(NX2))
#endif
    allocate(run_times(repeats), sorted_times(repeats))

    ! Initialize grid and precomputed tables
    call init_grid()
    call system_clock(count_rate=clk_rate)

    ! Warmup runs (not timed in final statistics)
    sink_val = 0.0d0
    psi_iters_total = 0
    final_poisson_res = 0.0d0
    do r = 1, warmup
        call init_state()
        call run_simulation(steps, .false., psi_iters_total, final_poisson_res, t_paused, sink_val)
    end do
    if (warmup > 0) then
        call emit_progress(0.0d0, 0, repeats, 'warmup complete')
    end if

    ! Timed repeats
    do r = 1, repeats
        call init_state()
        t_paused = 0_int64
        call system_clock(t0)
        call run_simulation(steps, (r == repeats), psi_iters_total, final_poisson_res, t_paused, sink_val)
        call system_clock(t1)
        elapsed = real(t1 - t0 - t_paused, real64) / real(clk_rate, real64)
        run_times(r) = elapsed
        call emit_progress_repeat(r, repeats, elapsed)
    end do

    ! Prevent dead-code elimination of unused tracking variables when F1=0
    if (sink_val == 1.23456789d300) then
        write(output_unit, *) sink_val
    end if

    ! Timing statistics
    sorted_times = run_times
    call sort_real64(sorted_times, repeats)
    if (mod(repeats, 2) == 1) then
        median_s = sorted_times((repeats + 1) / 2)
    else
        median_s = 0.5d0 * (sorted_times(repeats / 2) + sorted_times(repeats / 2 + 1))
    end if
    min_s = sorted_times(1)
    mean_s = sum(run_times) / real(repeats, real64)
    if (steps > 0) then
        sec_per_step = median_s / real(steps, real64)
    else
        sec_per_step = 0.0d0
    end if

    ! Verification against binary reference states
    allocate(ref_omega(NX2, MY2), ref_psi(NX2, MY2), ref_u(NX2, MY2), ref_v(NX2, MY2))
    call load_bin_ref(jacobi_ref_path, ref_omega, ref_psi, ref_u, ref_v, ok_j)
    if (ok_j) then
        j_err_om = maxval(abs(Omega - ref_omega))
        j_err_ps = maxval(abs(Psi - ref_psi))
        j_err_u  = maxval(abs(u - ref_u))
        j_err_v  = maxval(abs(v - ref_v))
        max_err_jacobi = max(j_err_om, j_err_ps, j_err_u, j_err_v)
    else
        j_err_om = -1.0d0; j_err_ps = -1.0d0; j_err_u = -1.0d0; j_err_v = -1.0d0
        max_err_jacobi = -1.0d0
    end if

    call load_bin_ref(exact_ref_path, ref_omega, ref_psi, ref_u, ref_v, ok_e)
    if (ok_e) then
        e_err_om = maxval(abs(Omega - ref_omega))
        e_err_ps = maxval(abs(Psi - ref_psi))
        e_err_u  = maxval(abs(u - ref_u))
        e_err_v  = maxval(abs(v - ref_v))
        max_err_exact = max(e_err_om, e_err_ps, e_err_u, e_err_v)
    else
        e_err_om = -1.0d0; e_err_ps = -1.0d0; e_err_u = -1.0d0; e_err_v = -1.0d0
        max_err_exact = -1.0d0
    end if

    ! Emit final JSON result line
    call emit_result_json()

contains

    subroutine parse_cli(rep, warm, stp, jpath, epath, lbl)
        integer, intent(inout) :: rep, warm, stp
        character(len=*), intent(inout) :: jpath, epath, lbl
        integer :: argc, idx, ios
        character(len=512) :: arg, val

        argc = command_argument_count()
        idx = 1
        do while (idx <= argc)
            call get_command_argument(idx, arg)
            select case (trim(arg))
            case ('--repeats')
                if (idx + 1 <= argc) then
                    idx = idx + 1
                    call get_command_argument(idx, val)
                    read(val, *, iostat=ios) rep
                end if
            case ('--warmup')
                if (idx + 1 <= argc) then
                    idx = idx + 1
                    call get_command_argument(idx, val)
                    read(val, *, iostat=ios) warm
                end if
            case ('--steps')
                if (idx + 1 <= argc) then
                    idx = idx + 1
                    call get_command_argument(idx, val)
                    read(val, *, iostat=ios) stp
                end if
            case ('--jacobi-ref')
                if (idx + 1 <= argc) then
                    idx = idx + 1
                    call get_command_argument(idx, jpath)
                end if
            case ('--exact-ref')
                if (idx + 1 <= argc) then
                    idx = idx + 1
                    call get_command_argument(idx, epath)
                end if
            case ('--label')
                if (idx + 1 <= argc) then
                    idx = idx + 1
                    call get_command_argument(idx, lbl)
                end if
            end select
            idx = idx + 1
        end do
        if (rep < 1) rep = 1
        if (warm < 0) warm = 0
        if (stp < 0) stp = 0
    end subroutine parse_cli

    subroutine init_grid()
        integer :: i, j
#ifdef F2_PRECOMP_ALG
        real(real64) :: d6, amewa_term
#endif

        ! Reproduce original Fortran linspace arithmetic
        dx = abs(XMAX - XMIN) / real(NX2 - 1, real64)
        x(1) = XMIN
        x(NX2) = XMAX
        do i = 2, NX2 - 1
            x(i) = XMIN + dx * real(i - 1, real64)
        end do
        dx2 = 2.0d0 * dx
        dxx = dx * dx

        dy = abs(YMAX - YMIN) / real(MY2 - 1, real64)
        y(1) = YMIN
        y(MY2) = YMAX
        do j = 2, MY2 - 1
            y(j) = YMIN + dy * real(j - 1, real64)
        end do
        dy2 = 2.0d0 * dy
        dyy = dy * dy

        do j = 1, MY2
            do i = 1, NX2
                DM(i,j) = sqrt(x(i)**2 + y(j)**2)
                DM2(i,j) = DM(i,j) * DM(i,j)
            end do
        end do

        kappa2 = (dx / dy)**2
        kappaA = 1.0d0 / (2.0d0 * (1.0d0 + kappa2))
        cx = DT / dx
        cx2 = 0.5d0 * cx
        cy = DT / dy
        cy2 = 0.5d0 * cy
        alphaX = DT / (dxx * RE)
        alphaY = DT / (dyy * RE)
        alpha = 2.0d0 * alphaX + 2.0d0 * alphaY
        amewa = real(IA - ((NX + 1) / 2 + 1), real64) * dx

        c_x = kappaA
        c_y = kappaA * kappa2
        c_rhs = kappaA * dxx

#ifdef F2_PRECOMP_ALG
        do j = 1, MY2
            do i = 1, NX2
                inv_DM(i,j) = 1.0d0 / DM(i,j)
                inv_DM2(i,j) = 1.0d0 / DM2(i,j)
                inv_dy2_DM(i,j) = 1.0d0 / (dy2 * DM(i,j))
                inv_dx2_DM(i,j) = 1.0d0 / (dx2 * DM(i,j))
            end do
        end do

        amewa_term = -0.5d0 * amewa * sqrt(amewa**2 + 1.0d0) - 0.5d0 * sinh(amewa)
        do i = 1, NX2
            sqrt_x2_p1(i) = sqrt(x(i)**2 + 1.0d0)
            jet_prim(i) = -C0 * (amewa_term + 0.5d0 * x(i) * sqrt_x2_p1(i) + 0.5d0 * sinh(x(i)))
            d6 = x(i)**2 + y(1)**2
            inv_2dyy_d6(i) = 1.0d0 / (2.0d0 * dyy * d6)
            inv_2dx_d6(i)  = 1.0d0 / (dx2 * d6)
            upper_psi(i) = (x(i) + CIRC_A) * (y(MY2) - 1.0d0)
            upper_u(i)   = (x(i) + CIRC_A) * inv_DM(i, MY2)
            upper_v(i)   = -(y(MY2) - 1.0d0) * inv_DM(i, MY2)
        end do

        do j = 1, MY2
            left_psi(j)  = (x(1) + CIRC_A) * (y(j) - 1.0d0)
            left_u(j)    = (x(1) + CIRC_A) * inv_DM(1, j)
            left_v(j)    = -(y(j) - 1.0d0) * inv_DM(1, j)
            right_psi(j) = (x(NX2) + CIRC_A) * (y(j) - 1.0d0)
            right_u(j)   = (x(NX2) + CIRC_A) * inv_DM(NX2, j)
            right_v(j)   = -(y(j) - 1.0d0) * inv_DM(NX2, j)
        end do
#endif
    end subroutine init_grid

    subroutine init_state()
        integer :: i, j

        do j = 1, MY2
            do i = 1, NX2
                v(i,j) = -(y(j) - 1.0d0) / DM(i,j)
                Psi(i,j) = (x(i) + CIRC_A) * (y(j) - 1.0d0)
                Omega(i,j) = 0.0d0
            end do
        end do

        u(:, 1) = 0.0d0
        do j = 2, MY2
            do i = 1, NX2
                u(i,j) = (x(i) + CIRC_A) / DM(i,j)
            end do
        end do

        do i = 1, NX2
            Omega(i,1) = (7.0d0*Psi(i,1) - 8.0d0*Psi(i,2) + Psi(i,3)) / (2.0d0*dyy) / DM2(i,1)
        end do

        PsiB = Psi
    end subroutine init_state

    subroutine run_simulation(nsteps, measure_res, total_kpsi, final_res, paused_ticks, sink)
        integer, intent(in) :: nsteps
        logical, intent(in) :: measure_res
        integer, intent(out) :: total_kpsi
        real(real64), intent(out) :: final_res
        integer(int64), intent(inout) :: paused_ticks
        real(real64), intent(inout) :: sink

        integer :: k, i, j, kPsi
        integer(int64) :: tp0, tp1
        real(real64) :: t, f, OmTol, PsiTol
        real(real64) :: minu, maxu, minv, maxv
#ifndef F2_PRECOMP_ALG
        real(real64) :: d6
#endif
#ifndef F1_LOOP_ORDER
        real(real64) :: currentminu, currentmaxu, currentminv, currentmaxv
#endif

        total_kpsi = 0
        OmTol = 0.0d0; PsiTol = 0.0d0
        minu = 0.0d0; maxu = 0.0d0; minv = 0.0d0; maxv = 0.0d0

        do k = 1, nsteps
            OmTol = 0.0d0
            PsiTol = 0.0d0

            ! 1. Snapshot Omega0 and Psi0_step
            call copy_snapshot(Omega, Psi, Omega0, Psi0_step)

            ! 2. Vorticity transport step (OmegaCalc)
#ifdef F2_PRECOMP_ALG
            call compute_omega_precomp(Omega, Omega0, u, v, DM, inv_DM2)
#else
            call compute_omega_orig(Omega, Omega0, u, v, DM, DM2)
#endif

            ! 3. Streamfunction Poisson Jacobi solve (PsiCalc)
            call compute_psi(kPsi)
            total_kpsi = total_kpsi + kPsi

            ! Measure final Poisson residual right after PsiCalc (before boundaries),
            ! pausing the clock so verification work adds zero timing bias.
            if (measure_res .and. k == nsteps) then
                call system_clock(tp0)
                final_res = compute_poisson_residual()
                call system_clock(tp1)
                paused_ticks = paused_ticks + (tp1 - tp0)
            end if

            ! 4. Boundary conditions (Lower, Upper, Side)
            t = real(k, real64) * DT
            f = sin(2.0d0 * PI * FREQ * t)

            ! Lower and Upper BCs MUST remain strictly sequential in i = 1..NX2
            ! because the jet vorticity term reads v(i+1,1) from the previous
            ! timestep and v(i-1,1) from the current timestep.
            do i = 1, NX2
                Psi(i,1) = 0.0d0
#ifdef F2_PRECOMP_ALG
                if (i >= IA .and. i <= IB) then
                    Psi(i,1) = jet_prim(i) * f
                end if
                if (i > IB) then
                    Psi(i,1) = Psi(IB,1)
                end if
                Omega(i,1) = (7.0d0*Psi(i,1) - 8.0d0*Psi(i,2) + Psi(i,3)) * inv_2dyy_d6(i)
                u(i,1) = 0.0d0
                v(i,1) = 0.0d0
                if (i > IA .and. i < IB) then
                    v(i,1) = C0 * f
                end if
                if (i >= (IA - 1) .and. i <= (IB + 1)) then
                    Omega(i,1) = Omega(i,1) + &
                        (v(i+1,1)*sqrt_x2_p1(i+1) - v(i-1,1)*sqrt_x2_p1(i-1)) * inv_2dx_d6(i)
                end if

                Omega(i,MY2) = 0.0d0
                Psi(i,MY2)   = upper_psi(i)
                u(i,MY2)     = upper_u(i)
                v(i,MY2)     = upper_v(i)
#else
                d6 = x(i)**2 + y(1)**2
                if (i >= IA .and. i <= IB) then
                    Psi(i,1) = (-C0 * (0.0d0 - 0.5d0*amewa*sqrt(amewa**2 + 1.0d0) - 0.5d0*sinh(amewa) &
                        + 0.5d0*x(i)*sqrt(x(i)**2 + 1.0d0) + 0.5d0*sinh(x(i)))) * f
                end if
                if (i > IB) then
                    Psi(i,1) = Psi(IB,1)
                end if
                Omega(i,1) = (7.0d0*Psi(i,1) - 8.0d0*Psi(i,2) + Psi(i,3)) / (2.0d0*dyy) / d6
                u(i,1) = 0.0d0
                v(i,1) = 0.0d0
                if (i > IA .and. i < IB) then
                    v(i,1) = C0 * f
                end if
                if (i >= (IA - 1) .and. i <= (IB + 1)) then
                    Omega(i,1) = Omega(i,1) + &
                        (v(i+1,1)*sqrt(x(i+1)**2 + 1.0d0) - v(i-1,1)*sqrt(x(i-1)**2 + 1.0d0)) / (2.0d0*dx) / d6
                end if

                Omega(i,MY2) = 0.0d0
                Psi(i,MY2)   = (x(i) + CIRC_A) * (y(MY2) - 1.0d0)
                u(i,MY2)     = (x(i) + CIRC_A) / DM(i,MY2)
                v(i,MY2)     = -(y(MY2) - 1.0d0) / DM(i,MY2)
#endif
            end do

            ! Side BCs (left i=1, right i=NX2)
            do j = 2, MY + 1
                if (j <= IBL) then
                    Omega(1,j) = Omega(2,j)
                    Psi(1,j)   = Psi(2,j)
                    u(1,j)     = u(2,j)
                    v(1,j)     = v(2,j)
                else
                    Omega(1,j) = 0.0d0
#ifdef F2_PRECOMP_ALG
                    Psi(1,j)   = left_psi(j)
                    u(1,j)     = left_u(j)
                    v(1,j)     = left_v(j)
#else
                    Psi(1,j)   = (x(1) + CIRC_A) * (y(j) - 1.0d0)
                    u(1,j)     = (x(1) + CIRC_A) / DM(1,j)
                    v(1,j)     = -(y(j) - 1.0d0) / DM(1,j)
#endif
                end if
            end do

            do j = 2, MY + 1
                if (j <= IBL) then
                    Omega(NX2,j) = Omega(NX+1,j)
                    Psi(NX2,j)   = Psi(NX+1,j)
                    u(NX2,j)     = u(NX+1,j)
                    v(NX2,j)     = v(NX+1,j)
                else
                    Omega(NX2,j) = 0.0d0
#ifdef F2_PRECOMP_ALG
                    Psi(NX2,j)   = right_psi(j)
                    u(NX2,j)     = right_u(j)
                    v(NX2,j)     = right_v(j)
#else
                    Psi(NX2,j)   = (x(NX2) + CIRC_A) * (y(j) - 1.0d0)
                    u(NX2,j)     = (x(NX2) + CIRC_A) / DM(NX2,j)
                    v(NX2,j)     = -(y(j) - 1.0d0) / DM(NX2,j)
#endif
                end if
            end do

            ! 5. Interior velocities (u, v) and step max change check (OmTol, PsiTol)
#ifdef F1_LOOP_ORDER
#ifdef F2_PRECOMP_ALG
            call compute_uv_and_tol_f1_precomp(Psi, u, v, inv_dy2_DM, inv_dx2_DM, &
                Omega, Omega0, Psi0_step, OmTol, PsiTol)
#else
            call compute_uv_and_tol_f1_orig(Psi, u, v, DM, &
                Omega, Omega0, Psi0_step, OmTol, PsiTol)
#endif
#else
            ! F1 OFF: original row-major loops, external UCalc/VCalc calls,
            ! and original inner-loop if (i == Nx .and. j == My) minval/maxval check
#ifdef F4_OPENMP
            !$OMP PARALLEL DEFAULT(SHARED) PRIVATE(i, j, currentminu, currentmaxu, currentminv, currentmaxv)
            !$OMP DO SCHEDULE(STATIC)
#endif
            do i = 2, NX + 1
                do j = 2, MY + 1
#ifdef F2_PRECOMP_ALG
                    call UCalc_precomp(NX, MY, i, j, Psi, u, inv_dy2_DM)
                    call VCalc_precomp(NX, MY, i, j, Psi, v, inv_dx2_DM)
#else
                    call UCalc(NX, MY, i, j, dy2, Psi, u, DM)
                    call VCalc(NX, MY, i, j, dx2, Psi, v, DM)
#endif
                    if (i == NX .and. j == MY) then
                        currentminu = minval(u)
                        currentmaxu = maxval(u)
                        currentminv = minval(v)
                        currentmaxv = maxval(v)
                        minu = min(minu, currentminu)
                        maxu = max(maxu, currentmaxu)
                        minv = min(minv, currentminv)
                        maxv = max(maxv, currentmaxv)
                    end if
                end do
            end do
#ifdef F4_OPENMP
            !$OMP END DO
            !$OMP DO SCHEDULE(STATIC) REDUCTION(max:OmTol, PsiTol)
#endif
            do i = 1, NX2
                do j = 1, MY2
#ifdef F3_PINGPONG
                    OmTol = max(OmTol, abs(Omega(i,j) - Omega0(i,j)))
                    PsiTol = max(PsiTol, abs(Psi(i,j) - Psi0_step(i,j)))
#else
                    if (abs(Omega(i,j) - Omega0(i,j)) > OmTol) OmTol = abs(Omega(i,j) - Omega0(i,j))
                    if (abs(Psi(i,j) - Psi0_step(i,j)) > PsiTol) PsiTol = abs(Psi(i,j) - Psi0_step(i,j))
#endif
                end do
            end do
#ifdef F4_OPENMP
            !$OMP END DO
            !$OMP END PARALLEL
#endif
#endif
        end do

        sink = sink + OmTol + PsiTol + minu + maxu + minv + maxv
    end subroutine run_simulation

    subroutine copy_snapshot(om, ps, om0, ps0)
        real(real64), intent(in) :: om(NX2, MY2), ps(NX2, MY2)
        real(real64), intent(out) :: om0(NX2, MY2), ps0(NX2, MY2)
        integer :: i, j

#ifdef F1_LOOP_ORDER
#ifdef F4_OPENMP
        !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(i, j)
#endif
        do j = 1, MY2
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 1, NX2
                om0(i,j) = om(i,j)
                ps0(i,j) = ps(i,j)
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END PARALLEL DO
#endif
#else
#ifdef F4_OPENMP
        !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(i, j)
#endif
        do i = 1, NX2
            do j = 1, MY2
                om0(i,j) = om(i,j)
                ps0(i,j) = ps(i,j)
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END PARALLEL DO
#endif
#endif
    end subroutine copy_snapshot

#ifdef F1_LOOP_ORDER
#ifdef F2_PRECOMP_ALG
    subroutine compute_uv_and_tol_f1_precomp(ps, u_arr, v_arr, idy_dm, idx_dm, om, om0, ps0, om_tol, ps_tol)
        real(real64), intent(in) :: ps(NX2, MY2), idy_dm(NX2, MY2), idx_dm(NX2, MY2)
        real(real64), intent(in) :: om(NX2, MY2), om0(NX2, MY2), ps0(NX2, MY2)
        real(real64), intent(inout) :: u_arr(NX2, MY2), v_arr(NX2, MY2)
        real(real64), intent(inout) :: om_tol, ps_tol
        integer :: i, j
#ifdef F3_PINGPONG
        real(real64) :: col_om, col_ps
#endif

#ifdef F4_OPENMP
#ifdef F3_PINGPONG
        !$OMP PARALLEL DEFAULT(SHARED) PRIVATE(i, j, col_om, col_ps)
#else
        !$OMP PARALLEL DEFAULT(SHARED) PRIVATE(i, j)
#endif
        !$OMP DO SCHEDULE(STATIC)
#endif
        do j = 2, MY + 1
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 2, NX + 1
                u_arr(i,j) = (ps(i,j+1) - ps(i,j-1)) * idy_dm(i,j)
                v_arr(i,j) = -(ps(i+1,j) - ps(i-1,j)) * idx_dm(i,j)
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END DO
        !$OMP DO SCHEDULE(STATIC) REDUCTION(max:om_tol, ps_tol)
#endif
        do j = 1, MY2
#ifdef F3_PINGPONG
            col_om = 0.0d0
            col_ps = 0.0d0
#ifdef F4_OPENMP
            !$OMP SIMD REDUCTION(max:col_om, col_ps)
#endif
            do i = 1, NX2
                col_om = max(col_om, abs(om(i,j) - om0(i,j)))
                col_ps = max(col_ps, abs(ps(i,j) - ps0(i,j)))
            end do
            om_tol = max(om_tol, col_om)
            ps_tol = max(ps_tol, col_ps)
#else
            do i = 1, NX2
                if (abs(om(i,j) - om0(i,j)) > om_tol) om_tol = abs(om(i,j) - om0(i,j))
                if (abs(ps(i,j) - ps0(i,j)) > ps_tol) ps_tol = abs(ps(i,j) - ps0(i,j))
            end do
#endif
        end do
#ifdef F4_OPENMP
        !$OMP END DO
        !$OMP END PARALLEL
#endif
    end subroutine compute_uv_and_tol_f1_precomp
#else
    subroutine compute_uv_and_tol_f1_orig(ps, u_arr, v_arr, dm_arr, om, om0, ps0, om_tol, ps_tol)
        real(real64), intent(in) :: ps(NX2, MY2), dm_arr(NX2, MY2)
        real(real64), intent(in) :: om(NX2, MY2), om0(NX2, MY2), ps0(NX2, MY2)
        real(real64), intent(inout) :: u_arr(NX2, MY2), v_arr(NX2, MY2)
        real(real64), intent(inout) :: om_tol, ps_tol
        integer :: i, j
#ifdef F3_PINGPONG
        real(real64) :: col_om, col_ps
#endif

#ifdef F4_OPENMP
#ifdef F3_PINGPONG
        !$OMP PARALLEL DEFAULT(SHARED) PRIVATE(i, j, col_om, col_ps)
#else
        !$OMP PARALLEL DEFAULT(SHARED) PRIVATE(i, j)
#endif
        !$OMP DO SCHEDULE(STATIC)
#endif
        do j = 2, MY + 1
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 2, NX + 1
                u_arr(i,j) = (ps(i,j+1) - ps(i,j-1)) / dy2 / dm_arr(i,j)
                v_arr(i,j) = -(ps(i+1,j) - ps(i-1,j)) / dx2 / dm_arr(i,j)
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END DO
        !$OMP DO SCHEDULE(STATIC) REDUCTION(max:om_tol, ps_tol)
#endif
        do j = 1, MY2
#ifdef F3_PINGPONG
            col_om = 0.0d0
            col_ps = 0.0d0
#ifdef F4_OPENMP
            !$OMP SIMD REDUCTION(max:col_om, col_ps)
#endif
            do i = 1, NX2
                col_om = max(col_om, abs(om(i,j) - om0(i,j)))
                col_ps = max(col_ps, abs(ps(i,j) - ps0(i,j)))
            end do
            om_tol = max(om_tol, col_om)
            ps_tol = max(ps_tol, col_ps)
#else
            do i = 1, NX2
                if (abs(om(i,j) - om0(i,j)) > om_tol) om_tol = abs(om(i,j) - om0(i,j))
                if (abs(ps(i,j) - ps0(i,j)) > ps_tol) ps_tol = abs(ps(i,j) - ps0(i,j))
            end do
#endif
        end do
#ifdef F4_OPENMP
        !$OMP END DO
        !$OMP END PARALLEL
#endif
    end subroutine compute_uv_and_tol_f1_orig
#endif
#endif

#ifdef F2_PRECOMP_ALG
    subroutine compute_omega_precomp(om, om0, u_arr, v_arr, dm_arr, inv_dm2_arr)
        real(real64), intent(inout) :: om(NX2, MY2)
        real(real64), intent(in) :: om0(NX2, MY2), u_arr(NX2, MY2), v_arr(NX2, MY2)
        real(real64), intent(in) :: dm_arr(NX2, MY2), inv_dm2_arr(NX2, MY2)
        integer :: i, j
        real(real64) :: inv2

#ifdef F1_LOOP_ORDER
#ifdef F4_OPENMP
        !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(i, j, inv2)
#endif
        do j = 2, MY + 1
#ifdef F4_OPENMP
            !$OMP SIMD PRIVATE(inv2)
#endif
            do i = 2, NX + 1
                inv2 = inv_dm2_arr(i,j)
                om(i,j) = om0(i,j) + inv2 * ( &
                    -alpha * om0(i,j) + &
                    om0(i+1,j) * (-cx2*u_arr(i+1,j)*dm_arr(i+1,j) + alphaX) + &
                    om0(i-1,j) * ( cx2*u_arr(i-1,j)*dm_arr(i-1,j) + alphaX) + &
                    om0(i,j+1) * (-cy2*v_arr(i,j+1)*dm_arr(i,j+1) + alphaY) + &
                    om0(i,j-1) * ( cy2*v_arr(i,j-1)*dm_arr(i,j-1) + alphaY) )
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END PARALLEL DO
#endif
#else
#ifdef F4_OPENMP
        !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(i, j, inv2)
#endif
        do i = 2, NX + 1
            do j = 2, MY + 1
                inv2 = inv_dm2_arr(i,j)
                om(i,j) = om0(i,j) + inv2 * ( &
                    -alpha * om0(i,j) + &
                    om0(i+1,j) * (-cx2*u_arr(i+1,j)*dm_arr(i+1,j) + alphaX) + &
                    om0(i-1,j) * ( cx2*u_arr(i-1,j)*dm_arr(i-1,j) + alphaX) + &
                    om0(i,j+1) * (-cy2*v_arr(i,j+1)*dm_arr(i,j+1) + alphaY) + &
                    om0(i,j-1) * ( cy2*v_arr(i,j-1)*dm_arr(i,j-1) + alphaY) )
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END PARALLEL DO
#endif
#endif
    end subroutine compute_omega_precomp
#else
    subroutine compute_omega_orig(om, om0, u_arr, v_arr, dm_arr, dm2_arr)
        real(real64), intent(inout) :: om(NX2, MY2)
        real(real64), intent(in) :: om0(NX2, MY2), u_arr(NX2, MY2), v_arr(NX2, MY2)
        real(real64), intent(in) :: dm_arr(NX2, MY2), dm2_arr(NX2, MY2)
        integer :: i, j

#ifdef F1_LOOP_ORDER
#ifdef F4_OPENMP
        !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(i, j)
#endif
        do j = 2, MY + 1
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 2, NX + 1
                om(i,j) = om0(i,j)*(1.0d0 - alpha/dm2_arr(i,j)) + &
                    om0(i+1,j)*(-cx2*u_arr(i+1,j)*dm_arr(i+1,j) + alphaX)/dm2_arr(i,j) + &
                    om0(i-1,j)*( cx2*u_arr(i-1,j)*dm_arr(i-1,j) + alphaX)/dm2_arr(i,j) + &
                    om0(i,j+1)*(-cy2*v_arr(i,j+1)*dm_arr(i,j+1) + alphaY)/dm2_arr(i,j) + &
                    om0(i,j-1)*( cy2*v_arr(i,j-1)*dm_arr(i,j-1) + alphaY)/dm2_arr(i,j)
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END PARALLEL DO
#endif
#else
#ifdef F4_OPENMP
        !$OMP PARALLEL DO SCHEDULE(STATIC) PRIVATE(i, j)
#endif
        do i = 2, NX + 1
            do j = 2, MY + 1
                om(i,j) = om0(i,j)*(1.0d0 - alpha/dm2_arr(i,j)) + &
                    om0(i+1,j)*(-cx2*u_arr(i+1,j)*dm_arr(i+1,j) + alphaX)/dm2_arr(i,j) + &
                    om0(i-1,j)*( cx2*u_arr(i-1,j)*dm_arr(i-1,j) + alphaX)/dm2_arr(i,j) + &
                    om0(i,j+1)*(-cy2*v_arr(i,j+1)*dm_arr(i,j+1) + alphaY)/dm2_arr(i,j) + &
                    om0(i,j-1)*( cy2*v_arr(i,j-1)*dm_arr(i,j-1) + alphaY)/dm2_arr(i,j)
            end do
        end do
#ifdef F4_OPENMP
        !$OMP END PARALLEL DO
#endif
#endif
    end subroutine compute_omega_orig
#endif

#ifdef F4_OPENMP
    ! Sense-reversing OpenMP atomic spin-barrier (cache-line separated counter & sense).
    ! Avoids macOS libgomp's POSIX pthread_mutex + semaphore syscall barrier (~20-35us),
    ! achieving ~200ns synchronization across P-cores using standard OpenMP 5.1 atomics.
    subroutine omp_spin_barrier(bar_state, nt, local_sense)
        integer, intent(inout) :: bar_state(PAD_INT, 2)
        integer, intent(in) :: nt
        integer, intent(inout) :: local_sense
        integer :: arrived, cur_sense

        if (nt <= 1) return
        local_sense = 1 - local_sense

        !$OMP FLUSH
        !$OMP ATOMIC CAPTURE SEQ_CST
        bar_state(1, 1) = bar_state(1, 1) + 1
        arrived = bar_state(1, 1)
        !$OMP END ATOMIC

        if (arrived == nt) then
            !$OMP ATOMIC WRITE RELAXED
            bar_state(1, 1) = 0
            !$OMP END ATOMIC
            !$OMP FLUSH
            !$OMP ATOMIC WRITE RELEASE
            bar_state(1, 2) = local_sense
            !$OMP END ATOMIC
        else
            do
                !$OMP ATOMIC READ ACQUIRE
                cur_sense = bar_state(1, 2)
                !$OMP END ATOMIC
                if (cur_sense == local_sense) exit
            end do
        end if
    end subroutine omp_spin_barrier
#endif

    subroutine compute_psi(kPsi)
        integer, intent(out) :: kPsi
        integer :: k_local
#ifdef F3_PINGPONG
        integer :: i, j
#endif
        real(real64) :: PsiTol_local, local_max
#ifdef F3_PINGPONG
        real(real64), pointer, contiguous :: src(:,:), dst(:,:), tmp(:,:)
#endif
#ifdef F4_OPENMP
        integer :: tid, nt, p_idx, t_idx, local_sense
        integer :: o_start, o_end, full_start, full_end, chunk, rem
        integer :: bar_state(PAD_INT, 2)
#endif

        kPsi = 0

#ifdef F3_PINGPONG
        ! Synchronize ONLY the 4 boundary strips into PsiB (1200 elems vs 80,601)
        do i = 1, NX2
            PsiB(i, 1)   = Psi(i, 1)
            PsiB(i, MY2) = Psi(i, MY2)
        end do
        do j = 2, MY + 1
            PsiB(1, j)   = Psi(1, j)
            PsiB(NX2, j) = Psi(NX2, j)
        end do
#endif

#ifdef F4_OPENMP
        bar_state = 0
        ! Hoist PARALLEL region outside the entire RHS precomp + Jacobi do-while loop!
#ifdef F3_PINGPONG
        !$OMP PARALLEL DEFAULT(SHARED) &
        !$OMP PRIVATE(k_local, PsiTol_local, local_max, tid, nt, p_idx, t_idx, local_sense, &
        !$OMP         o_start, o_end, full_start, full_end, chunk, rem, src, dst, tmp)
#else
        !$OMP PARALLEL DEFAULT(SHARED) &
        !$OMP PRIVATE(k_local, PsiTol_local, local_max, tid, nt, p_idx, t_idx, local_sense, &
        !$OMP         o_start, o_end, full_start, full_end, chunk, rem)
#endif
        tid = omp_get_thread_num()
        nt = omp_get_num_threads()
        local_sense = 0
        p_idx = 0

        ! Static partition of outer loop (j when F1=1, i when F1=0)
#ifdef F1_LOOP_ORDER
        chunk = MY / nt
        rem = mod(MY, nt)
        o_start = 2 + tid * chunk + min(tid, rem)
        o_end   = o_start + chunk - 1 + merge(1, 0, tid < rem)

        chunk = MY2 / nt
        rem = mod(MY2, nt)
        full_start = 1 + tid * chunk + min(tid, rem)
        full_end   = full_start + chunk - 1 + merge(1, 0, tid < rem)
#else
        chunk = NX / nt
        rem = mod(NX, nt)
        o_start = 2 + tid * chunk + min(tid, rem)
        o_end   = o_start + chunk - 1 + merge(1, 0, tid < rem)

        chunk = NX2 / nt
        rem = mod(NX2, nt)
        full_start = 1 + tid * chunk + min(tid, rem)
        full_end   = full_start + chunk - 1 + merge(1, 0, tid < rem)
#endif

#ifdef F2_PRECOMP_ALG
        call precomp_rhs_slice(o_start, o_end, Omega, DM2, RHS)
        ! No barrier needed: every thread reads only its own o_start..o_end slice of RHS!
#endif

#ifdef F3_PINGPONG
        src => Psi
        dst => PsiB
#endif
        PsiTol_local = 1.0d0
        k_local = 0

        do while (PsiTol_local > TOL)
#ifndef F3_PINGPONG
            call copy_psi_slice(full_start, full_end, Psi, Psi0_jac)
            call omp_spin_barrier(bar_state, nt, local_sense)
#ifdef F2_PRECOMP_ALG
            call jacobi_sweep_precomp(o_start, o_end, Psi0_jac, Psi, RHS, local_max)
#else
            call jacobi_sweep_orig(o_start, o_end, Psi0_jac, Psi, Omega, DM2, local_max)
#endif
#else
#ifdef F2_PRECOMP_ALG
            call jacobi_sweep_precomp(o_start, o_end, src, dst, RHS, local_max)
#else
            call jacobi_sweep_orig(o_start, o_end, src, dst, Omega, DM2, local_max)
#endif
#endif
            thread_max(1, tid, p_idx) = local_max
            call omp_spin_barrier(bar_state, nt, local_sense)

            ! Race-free max reduction across double-buffered thread_max(:, p_idx)
            PsiTol_local = thread_max(1, 0, p_idx)
            do t_idx = 1, nt - 1
                PsiTol_local = max(PsiTol_local, thread_max(1, t_idx, p_idx))
            end do
            k_local = k_local + 1
            p_idx = 1 - p_idx
#ifdef F3_PINGPONG
            tmp => src
            src => dst
            dst => tmp
#endif
        end do

        if (tid == 0) kPsi = k_local

#ifdef F3_PINGPONG
        ! Copy converged interior back to Psi only if odd number of sweeps
        if (mod(k_local, 2) == 1) then
            call copy_interior_slice(o_start, o_end, PsiB, Psi)
        end if
#endif
        !$OMP END PARALLEL

#else
        ! F4 OFF: single-threaded deterministic execution
#ifdef F2_PRECOMP_ALG
#ifdef F1_LOOP_ORDER
        call precomp_rhs_slice(2, MY + 1, Omega, DM2, RHS)
#else
        call precomp_rhs_slice(2, NX + 1, Omega, DM2, RHS)
#endif
#endif

#ifdef F3_PINGPONG
        src => Psi
        dst => PsiB
#endif
        PsiTol_local = 1.0d0
        k_local = 0

        do while (PsiTol_local > TOL)
#ifndef F3_PINGPONG
#ifdef F1_LOOP_ORDER
            call copy_psi_slice(1, MY2, Psi, Psi0_jac)
#else
            call copy_psi_slice(1, NX2, Psi, Psi0_jac)
#endif
#ifdef F2_PRECOMP_ALG
#ifdef F1_LOOP_ORDER
            call jacobi_sweep_precomp(2, MY + 1, Psi0_jac, Psi, RHS, local_max)
#else
            call jacobi_sweep_precomp(2, NX + 1, Psi0_jac, Psi, RHS, local_max)
#endif
#else
#ifdef F1_LOOP_ORDER
            call jacobi_sweep_orig(2, MY + 1, Psi0_jac, Psi, Omega, DM2, local_max)
#else
            call jacobi_sweep_orig(2, NX + 1, Psi0_jac, Psi, Omega, DM2, local_max)
#endif
#endif
#else
#ifdef F2_PRECOMP_ALG
#ifdef F1_LOOP_ORDER
            call jacobi_sweep_precomp(2, MY + 1, src, dst, RHS, local_max)
#else
            call jacobi_sweep_precomp(2, NX + 1, src, dst, RHS, local_max)
#endif
#else
#ifdef F1_LOOP_ORDER
            call jacobi_sweep_orig(2, MY + 1, src, dst, Omega, DM2, local_max)
#else
            call jacobi_sweep_orig(2, NX + 1, src, dst, Omega, DM2, local_max)
#endif
#endif
            tmp => src
            src => dst
            dst => tmp
#endif
            PsiTol_local = local_max
            k_local = k_local + 1
        end do

        kPsi = k_local

#ifdef F3_PINGPONG
        if (mod(k_local, 2) == 1) then
#ifdef F1_LOOP_ORDER
            call copy_interior_slice(2, MY + 1, PsiB, Psi)
#else
            call copy_interior_slice(2, NX + 1, PsiB, Psi)
#endif
        end if
#endif
#endif
    end subroutine compute_psi

#ifdef F2_PRECOMP_ALG
    subroutine precomp_rhs_slice(s_start, s_end, om, dm2_arr, rhs_arr)
        integer, intent(in) :: s_start, s_end
        real(real64), intent(in) :: om(NX2, MY2), dm2_arr(NX2, MY2)
        real(real64), intent(inout) :: rhs_arr(NX2, MY2)
        integer :: i, j

#ifdef F1_LOOP_ORDER
        do j = s_start, s_end
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 2, NX + 1
                rhs_arr(i,j) = c_rhs * om(i,j) * dm2_arr(i,j)
            end do
        end do
#else
        do i = s_start, s_end
            do j = 2, MY + 1
                rhs_arr(i,j) = c_rhs * om(i,j) * dm2_arr(i,j)
            end do
        end do
#endif
    end subroutine precomp_rhs_slice
#endif

#ifndef F3_PINGPONG
    subroutine copy_psi_slice(s_start, s_end, psrc, pdst)
        integer, intent(in) :: s_start, s_end
        real(real64), intent(in) :: psrc(NX2, MY2)
        real(real64), intent(inout) :: pdst(NX2, MY2)
        integer :: i, j

#ifdef F1_LOOP_ORDER
        do j = s_start, s_end
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 1, NX2
                pdst(i,j) = psrc(i,j)
            end do
        end do
#else
        do i = s_start, s_end
            do j = 1, MY2
                pdst(i,j) = psrc(i,j)
            end do
        end do
#endif
    end subroutine copy_psi_slice
#else
    subroutine copy_interior_slice(s_start, s_end, psrc, pdst)
        integer, intent(in) :: s_start, s_end
        real(real64), intent(in) :: psrc(NX2, MY2)
        real(real64), intent(inout) :: pdst(NX2, MY2)
        integer :: i, j

#ifdef F1_LOOP_ORDER
        do j = s_start, s_end
#ifdef F4_OPENMP
            !$OMP SIMD
#endif
            do i = 2, NX + 1
                pdst(i,j) = psrc(i,j)
            end do
        end do
#else
        do i = s_start, s_end
            do j = 2, MY + 1
                pdst(i,j) = psrc(i,j)
            end do
        end do
#endif
    end subroutine copy_interior_slice
#endif

#ifdef F2_PRECOMP_ALG
    subroutine jacobi_sweep_precomp(s_start, s_end, psrc, pdst, rhs_arr, max_diff)
        integer, intent(in) :: s_start, s_end
        real(real64), intent(in) :: psrc(NX2, MY2), rhs_arr(NX2, MY2)
        real(real64), intent(inout) :: pdst(NX2, MY2)
        real(real64), intent(out) :: max_diff
        integer :: i, j
        real(real64) :: val, diff, cx_l, cy_l
#if defined(F1_LOOP_ORDER) && defined(F3_PINGPONG)
        real(real64) :: col_max
#endif

        cx_l = c_x
        cy_l = c_y
        max_diff = 0.0d0

#ifdef F1_LOOP_ORDER
        do j = s_start, s_end
#ifdef F3_PINGPONG
            col_max = 0.0d0
#ifdef F4_OPENMP
            !$OMP SIMD PRIVATE(val, diff) REDUCTION(max:col_max)
#endif
            do i = 2, NX + 1
                val = rhs_arr(i,j) + cx_l * (psrc(i+1,j) + psrc(i-1,j)) &
                                   + cy_l * (psrc(i,j+1) + psrc(i,j-1))
                pdst(i,j) = val
                diff = abs(val - psrc(i,j))
                col_max = max(col_max, diff)
            end do
            max_diff = max(max_diff, col_max)
#else
            do i = 2, NX + 1
                val = rhs_arr(i,j) + cx_l * (psrc(i+1,j) + psrc(i-1,j)) &
                                   + cy_l * (psrc(i,j+1) + psrc(i,j-1))
                pdst(i,j) = val
                diff = abs(val - psrc(i,j))
                if (diff > max_diff) max_diff = diff
            end do
#endif
        end do
#else
        ! F1 OFF: original row-major with backwards j = MY+1, 2, -1
        do i = s_start, s_end
            do j = MY + 1, 2, -1
                val = rhs_arr(i,j) + cx_l * (psrc(i+1,j) + psrc(i-1,j)) &
                                   + cy_l * (psrc(i,j+1) + psrc(i,j-1))
                pdst(i,j) = val
                diff = abs(val - psrc(i,j))
#ifdef F3_PINGPONG
                max_diff = max(max_diff, diff)
#else
                if (diff > max_diff) max_diff = diff
#endif
            end do
        end do
#endif
    end subroutine jacobi_sweep_precomp
#else
    subroutine jacobi_sweep_orig(s_start, s_end, psrc, pdst, om, dm2_arr, max_diff)
        integer, intent(in) :: s_start, s_end
        real(real64), intent(in) :: psrc(NX2, MY2), om(NX2, MY2), dm2_arr(NX2, MY2)
        real(real64), intent(inout) :: pdst(NX2, MY2)
        real(real64), intent(out) :: max_diff
        integer :: i, j
        real(real64) :: val, diff, ka_l, k2_l, dxx_l
#if defined(F1_LOOP_ORDER) && defined(F3_PINGPONG)
        real(real64) :: col_max
#endif

        ka_l = kappaA
        k2_l = kappa2
        dxx_l = dxx
        max_diff = 0.0d0

#ifdef F1_LOOP_ORDER
        do j = s_start, s_end
#ifdef F3_PINGPONG
            col_max = 0.0d0
#ifdef F4_OPENMP
            !$OMP SIMD PRIVATE(val, diff) REDUCTION(max:col_max)
#endif
            do i = 2, NX + 1
                val = ka_l * (dxx_l * om(i,j) * dm2_arr(i,j) + psrc(i+1,j) + psrc(i-1,j) &
                              + k2_l * (psrc(i,j+1) + psrc(i,j-1)))
                pdst(i,j) = val
                diff = abs(val - psrc(i,j))
                col_max = max(col_max, diff)
            end do
            max_diff = max(max_diff, col_max)
#else
            do i = 2, NX + 1
                val = ka_l * (dxx_l * om(i,j) * dm2_arr(i,j) + psrc(i+1,j) + psrc(i-1,j) &
                              + k2_l * (psrc(i,j+1) + psrc(i,j-1)))
                pdst(i,j) = val
                diff = abs(val - psrc(i,j))
                if (diff > max_diff) max_diff = diff
            end do
#endif
        end do
#else
        ! F1 OFF: original row-major with backwards j = MY+1, 2, -1
        do i = s_start, s_end
            do j = MY + 1, 2, -1
                val = ka_l * (dxx_l * om(i,j) * dm2_arr(i,j) + psrc(i+1,j) + psrc(i-1,j) &
                              + k2_l * (psrc(i,j+1) + psrc(i,j-1)))
                pdst(i,j) = val
                diff = abs(val - psrc(i,j))
#ifdef F3_PINGPONG
                max_diff = max(max_diff, diff)
#else
                if (diff > max_diff) max_diff = diff
#endif
            end do
        end do
#endif
    end subroutine jacobi_sweep_orig
#endif

    real(real64) function compute_poisson_residual() result(res)
        integer :: i, j
        real(real64) :: lap, rhs_val, coeff_c

        coeff_c = 2.0d0 * (1.0d0 + kappa2)
        res = 0.0d0
        do j = 2, MY + 1
            do i = 2, NX + 1
                lap = Psi(i+1,j) + Psi(i-1,j) + kappa2 * (Psi(i,j+1) + Psi(i,j-1)) - coeff_c * Psi(i,j)
                rhs_val = -dxx * Omega(i,j) * DM2(i,j)
                res = max(res, abs(lap - rhs_val))
            end do
        end do
    end function compute_poisson_residual

    subroutine load_bin_ref(path, r_om, r_ps, r_u, r_v, ok)
        character(len=*), intent(in) :: path
        real(real64), intent(out) :: r_om(NX2, MY2), r_ps(NX2, MY2), r_u(NX2, MY2), r_v(NX2, MY2)
        logical, intent(out) :: ok
        integer :: iu, ios

        ok = .false.
        open(newunit=iu, file=trim(path), access='stream', form='unformatted', &
             status='old', action='read', iostat=ios)
        if (ios /= 0) return
        read(iu, iostat=ios) r_om, r_ps, r_u, r_v
        close(iu)
        if (ios == 0) ok = .true.
    end subroutine load_bin_ref

    subroutine sort_real64(arr, n)
        integer, intent(in) :: n
        real(real64), intent(inout) :: arr(n)
        integer :: i, j
        real(real64) :: key

        do i = 2, n
            key = arr(i)
            j = i - 1
            do while (j >= 1)
                if (arr(j) <= key) exit
                arr(j + 1) = arr(j)
                j = j - 1
            end do
            arr(j + 1) = key
        end do
    end subroutine sort_real64

    function fmt_real(x) result(s)
        real(real64), intent(in) :: x
        character(len=32) :: s
        write(s, '(ES23.15E3)') x
        s = adjustl(s)
    end function fmt_real

    function fmt_fixed2(x) result(s)
        real(real64), intent(in) :: x
        character(len=32) :: s
        write(s, '(F12.2)') x
        s = adjustl(s)
    end function fmt_fixed2

    function fmt_fixed4(x) result(s)
        real(real64), intent(in) :: x
        character(len=32) :: s
        write(s, '(F14.4)') x
        s = adjustl(s)
    end function fmt_fixed4

    function fmt_int(k) result(s)
        integer, intent(in) :: k
        character(len=32) :: s
        write(s, '(I0)') k
        s = adjustl(s)
    end function fmt_int

    subroutine emit_progress(pct, cur, tot, msg)
        real(real64), intent(in) :: pct
        integer, intent(in) :: cur, tot
        character(len=*), intent(in) :: msg
        write(output_unit, '(A)') '@@PROGRESS {"pct": ' // trim(fmt_fixed2(pct)) // &
            ', "current": ' // trim(fmt_int(cur)) // &
            ', "total": ' // trim(fmt_int(tot)) // &
            ', "msg": "' // trim(msg) // '"}'
        flush(output_unit)
    end subroutine emit_progress

    subroutine emit_progress_repeat(cur, tot, sec)
        integer, intent(in) :: cur, tot
        real(real64), intent(in) :: sec
        real(real64) :: pct
        character(len=128) :: msg

        pct = 100.0d0 * real(cur, real64) / real(tot, real64)
        msg = 'repeat ' // trim(fmt_int(cur)) // '/' // trim(fmt_int(tot)) // &
              ' (' // trim(fmt_fixed4(sec)) // 's)'
        call emit_progress(pct, cur, tot, trim(msg))
    end subroutine emit_progress_repeat

    subroutine emit_result_json()
        character(len=2048) :: line
        line = '@@RESULT {' // &
            '"label": "' // trim(label_str) // '", ' // &
            '"language": "fortran", ' // &
            '"phase": "standard", ' // &
            '"flags": {' // &
                '"F1": ' // trim(fmt_int(FLAG_F1)) // ', ' // &
                '"F2": ' // trim(fmt_int(FLAG_F2)) // ', ' // &
                '"F3": ' // trim(fmt_int(FLAG_F3)) // ', ' // &
                '"F4": ' // trim(fmt_int(FLAG_F4)) // ', ' // &
                '"F5": ' // trim(fmt_int(FLAG_F5)) // &
            '}, ' // &
            '"median_seconds": ' // trim(fmt_real(median_s)) // ', ' // &
            '"min_seconds": ' // trim(fmt_real(min_s)) // ', ' // &
            '"mean_seconds": ' // trim(fmt_real(mean_s)) // ', ' // &
            '"seconds_per_step": ' // trim(fmt_real(sec_per_step)) // ', ' // &
            '"repeats": ' // trim(fmt_int(repeats)) // ', ' // &
            '"psi_iterations_total": ' // trim(fmt_int(psi_iters_total)) // ', ' // &
            '"max_err_vs_jacobi_ref": ' // trim(fmt_real(max_err_jacobi)) // ', ' // &
            '"max_err_vs_exact_ref": ' // trim(fmt_real(max_err_exact)) // ', ' // &
            '"final_poisson_residual": ' // trim(fmt_real(final_poisson_res)) // ', ' // &
            '"field_errors_jacobi": {' // &
                '"omega": ' // trim(fmt_real(j_err_om)) // ', ' // &
                '"psi": ' // trim(fmt_real(j_err_ps)) // ', ' // &
                '"u": ' // trim(fmt_real(j_err_u)) // ', ' // &
                '"v": ' // trim(fmt_real(j_err_v)) // &
            '}, ' // &
            '"field_errors_exact": {' // &
                '"omega": ' // trim(fmt_real(e_err_om)) // ', ' // &
                '"psi": ' // trim(fmt_real(e_err_ps)) // ', ' // &
                '"u": ' // trim(fmt_real(e_err_u)) // ', ' // &
                '"v": ' // trim(fmt_real(e_err_v)) // &
            '}, ' // &
            '"extra": {' // &
                '"threads": ' // trim(fmt_int(nthreads)) // ', ' // &
                '"compiler_flags": "' // trim(compiler_flags_str) // '"' // &
            '}}'
        write(output_unit, '(A)') trim(line)
        flush(output_unit)
    end subroutine emit_result_json

end program pfi_std

! ============================================================================
! External UCalc / VCalc subroutines (used when F1_LOOP_ORDER is OFF,
! mirroring FortranExperiments/PFI95OMPL_fast.f90)
! ============================================================================
subroutine UCalc(Nx, My, i, j, dy2, Psi, u, DM)
    use iso_fortran_env, only: real64
    implicit none
    integer, intent(in) :: Nx, My, i, j
    real(real64), intent(in) :: dy2
    real(real64), intent(in) :: Psi(Nx+2, My+2), DM(Nx+2, My+2)
    real(real64), intent(inout) :: u(Nx+2, My+2)
    u(i,j) = (Psi(i,j+1) - Psi(i,j-1)) / dy2 / DM(i,j)
end subroutine UCalc

subroutine VCalc(Nx, My, i, j, dx2, Psi, v, DM)
    use iso_fortran_env, only: real64
    implicit none
    integer, intent(in) :: Nx, My, i, j
    real(real64), intent(in) :: dx2
    real(real64), intent(in) :: Psi(Nx+2, My+2), DM(Nx+2, My+2)
    real(real64), intent(inout) :: v(Nx+2, My+2)
    v(i,j) = -(Psi(i+1,j) - Psi(i-1,j)) / dx2 / DM(i,j)
end subroutine VCalc

subroutine UCalc_precomp(Nx, My, i, j, Psi, u, inv_dy2_DM)
    use iso_fortran_env, only: real64
    implicit none
    integer, intent(in) :: Nx, My, i, j
    real(real64), intent(in) :: Psi(Nx+2, My+2), inv_dy2_DM(Nx+2, My+2)
    real(real64), intent(inout) :: u(Nx+2, My+2)
    u(i,j) = (Psi(i,j+1) - Psi(i,j-1)) * inv_dy2_DM(i,j)
end subroutine UCalc_precomp

subroutine VCalc_precomp(Nx, My, i, j, Psi, v, inv_dx2_DM)
    use iso_fortran_env, only: real64
    implicit none
    integer, intent(in) :: Nx, My, i, j
    real(real64), intent(in) :: Psi(Nx+2, My+2), inv_dx2_DM(Nx+2, My+2)
    real(real64), intent(inout) :: v(Nx+2, My+2)
    v(i,j) = -(Psi(i+1,j) - Psi(i-1,j)) * inv_dx2_DM(i,j)
end subroutine VCalc_precomp
