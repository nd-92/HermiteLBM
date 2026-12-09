/*---------------------------------------------------------------------------*\
|                                                                             |
| HermiteLBM: CUDA-based moment representation Lattice Boltzmann Method       |
| Developed at UDESC - State University of Santa Catarina                     |
| Website: https://www.udesc.br                                               |
| Github: https://github.com/Geoenergia-Lab/HermiteLBM                        |
|                                                                             |
\*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*\

Copyright (C) 2023 UDESC Geoenergia Lab
Authors: Nathan Duggins (Geoenergia Lab, UDESC)

This implementation is derived from concepts and algorithms developed in:
  MR-LBM: Moment Representation Lattice Boltzmann Method
  Copyright (C) 2021 CERNN
  Developed at Universidade Federal do Paraná (UFPR)
  Original authors: V. M. de Oliveira, M. A. de Souza, R. F. de Souza
  GitHub: https://github.com/CERNN/MR-LBM
  Licensed under GNU General Public License version 2

License
    This file is part of HermiteLBM.

    HermiteLBM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

Description
    Common main function definition for all LBM solvers

Namespace
    LBM

SourceFiles
    main.cuh

\*---------------------------------------------------------------------------*/

#ifndef __MBLBM_MAIN_CUH
#define __MBLBM_MAIN_CUH

#include "../../../src/momentBasedLBM/momentBasedLBM.cuh"

using namespace LBM;

// #define POD

#ifdef POD

namespace LBM
{
    // using highPrecision_t = double;
    using highPrecision_t = scalar_t;

    __device__ highPrecision_t dotProductResult = static_cast<highPrecision_t>(0);
    __device__ highPrecision_t phiNormSqResult = static_cast<highPrecision_t>(0);

    constexpr device::label_t ReductionBlockSize = 1024; // Any multiple of 32 up to 1024
    constexpr device::label_t MaxResidentThreads = 512 * 3;
    // constexpr device::label_t MaxResidentReductionBlocks = MaxResidentThreads / ReductionBlockSize;
    constexpr device::label_t MaxResidentReductionBlocks = 2;

    __launch_bounds__(block::maxThreads(), 1) static __global__ void UPrimeInitialisationKernel(
        const device::ptrColl_t devPtrs,
        const device::ptrCollection<3, scalar_t> UMean,
        const device::ptrCollection<3, scalar_t> phi)
    {
        // ---- global cell index ------------------------------------------------
        const thread::coordinate Tx;
        const block::coordinate Bx;
        const device::label_t idx = device::idx(Tx, Bx);

        // Calculate the instantaneous
        const thread::array<scalar_t, 3> resultInstantaneous = functionObjects::U::calculate(devPtrs, idx);

        // Read the mean values from global memory
        const thread::array<scalar_t, 3> resultMean = functionObjects::read(UMean, idx);

        // Update the prime value
        const thread::array<scalar_t, 3> resultPrimeNew = resultInstantaneous - resultMean;

        const thread::array<scalar_t, 3> scaledResultNew(
            resultPrimeNew[0] / velocitySetBase::scale_i<scalar_t>(),
            resultPrimeNew[1] / velocitySetBase::scale_i<scalar_t>(),
            resultPrimeNew[2] / velocitySetBase::scale_i<scalar_t>());

        // Write the prime value back to global
        functionObjects::save(scaledResultNew, phi, idx);
    }

    template <const device::label_t i, const device::label_t WarpSize = block::warp_size()>
    __device__ __host__ __attribute__((pure)) [[nodiscard]] inline consteval device::label_t warpSumDelta() noexcept
    {
        return WarpSize >> (i + static_cast<device::label_t>(1));
    }

    template <const device::label_t WarpSize = block::warp_size()>
    __device__ __host__ __attribute__((pure)) [[nodiscard]] inline consteval device::label_t n_warp_reductions() noexcept
    {
        device::label_t i = 0;
        for (device::label_t o = WarpSize / static_cast<device::label_t>(2); o > static_cast<device::label_t>(0); o >>= static_cast<device::label_t>(1))
        {
            i++;
        }
        return i;
    }

    template <typename... Ts>
    __device__ inline constexpr void warp_sum(Ts &...vals) noexcept
    {
        static_assert(sizeof...(Ts) > 0, "warp_sum requires at least one argument");

        constexpr device::label_t WarpSize = block::warp_size();
        static_assert((WarpSize & (WarpSize - 1)) == 0, "WarpSize must be a power of 2");

        // Always reduce across the warp width (32), never block::n_warps()
        device::constexpr_for<0, n_warp_reductions<WarpSize>()>(
            [&](const auto i)
            {
                ((vals += __shfl_down_sync(0xffffffffu, vals, warpSumDelta<i>())), ...);
            });
    }

    __launch_bounds__(block::maxThreads(), 1) static __global__ void updatePODMode(
        const device::ptrCollection<3, scalar_t> U,
        const device::ptrCollection<3, scalar_t> UMean,
        const device::ptrCollection<3, scalar_t> phi,
        const highPrecision_t eta_i)
    {
        const thread::coordinate Tx;
        const block::coordinate Bx;
        const device::label_t idx = device::idx(Tx, Bx);

        const scalar_t *const __restrict__ Ux = U.ptr<0>();
        const scalar_t *const __restrict__ Uy = U.ptr<1>();
        const scalar_t *const __restrict__ Uz = U.ptr<2>();
        const scalar_t *const __restrict__ Mx = UMean.ptr<0>();
        const scalar_t *const __restrict__ My = UMean.ptr<1>();
        const scalar_t *const __restrict__ Mz = UMean.ptr<2>();
        scalar_t *const __restrict__ phi_x = phi.ptr<0>();
        scalar_t *const __restrict__ phi_y = phi.ptr<1>();
        scalar_t *const __restrict__ phi_z = phi.ptr<2>();

        const highPrecision_t invNorm =
            (phiNormSqResult > static_cast<highPrecision_t>(0))
                ? static_cast<highPrecision_t>(1) / math::sqrt(phiNormSqResult)
                : static_cast<highPrecision_t>(0);
        const highPrecision_t yHat = dotProductResult * invNorm;

        const scalar_t alpha = static_cast<scalar_t>(invNorm * (static_cast<highPrecision_t>(1) - eta_i * yHat * yHat));
        const scalar_t beta = static_cast<scalar_t>((eta_i * yHat) / velocitySetBase::scale_i<highPrecision_t>());

        phi_x[idx] = alpha * phi_x[idx] + beta * (Ux[idx] - Mx[idx]);
        phi_y[idx] = alpha * phi_y[idx] + beta * (Uy[idx] - My[idx]);
        phi_z[idx] = alpha * phi_z[idx] + beta * (Uz[idx] - Mz[idx]);
    }

    __launch_bounds__(ReductionBlockSize, MaxResidentReductionBlocks) static __global__ void dotProduct_stage1(
        const device::ptrCollection<3, scalar_t> U,
        const device::ptrCollection<3, scalar_t> UMean,
        const device::ptrCollection<3, scalar_t> phi,
        highPrecision_t *const ptrRestrict blockDotSums,
        highPrecision_t *const ptrRestrict blockNormSqSums)
    {
        constexpr device::label_t WarpSize = block::warp_size();
        constexpr device::label_t nWarps = ReductionBlockSize / WarpSize;

        const device::label_t tid = threadIdx.x;
        const device::label_t idx = static_cast<device::label_t>(blockIdx.x) * ReductionBlockSize + tid;
        const device::label_t lane = tid & (WarpSize - 1);
        const device::label_t warpId = tid / WarpSize;

        __shared__ highPrecision_t warpDotSums[nWarps];
        __shared__ highPrecision_t warpNormSqSums[nWarps];

        const scalar_t *const __restrict__ Ux = U.ptr<0>();
        const scalar_t *const __restrict__ Uy = U.ptr<1>();
        const scalar_t *const __restrict__ Uz = U.ptr<2>();
        const scalar_t *const __restrict__ Mx = UMean.ptr<0>();
        const scalar_t *const __restrict__ My = UMean.ptr<1>();
        const scalar_t *const __restrict__ Mz = UMean.ptr<2>();
        const scalar_t *const __restrict__ phi_x = phi.ptr<0>();
        const scalar_t *const __restrict__ phi_y = phi.ptr<1>();
        const scalar_t *const __restrict__ phi_z = phi.ptr<2>();

        // All warps reduce
        {
            highPrecision_t localDot = static_cast<highPrecision_t>(0);
            highPrecision_t localNormSq = static_cast<highPrecision_t>(0);

            const device::label_t nCells = device::latticeMesh::nPoints[axis::X] * device::latticeMesh::nPoints[axis::Y] * device::latticeMesh::nPoints[axis::Z];

            if (idx < nCells)
            {
                const highPrecision_t ux = (static_cast<highPrecision_t>(Ux[idx]) - static_cast<highPrecision_t>(Mx[idx]));
                const highPrecision_t uy = (static_cast<highPrecision_t>(Uy[idx]) - static_cast<highPrecision_t>(My[idx]));
                const highPrecision_t uz = (static_cast<highPrecision_t>(Uz[idx]) - static_cast<highPrecision_t>(Mz[idx]));
                const highPrecision_t vx = static_cast<highPrecision_t>(phi_x[idx]);
                const highPrecision_t vy = static_cast<highPrecision_t>(phi_y[idx]);
                const highPrecision_t vz = static_cast<highPrecision_t>(phi_z[idx]);

                localDot = ux * vx + uy * vy + uz * vz;
                localNormSq = vx * vx + vy * vy + vz * vz;
            }

            warp_sum(localDot, localNormSq);

            if (lane == 0)
            {
                warpDotSums[warpId] = localDot;
                warpNormSqSums[warpId] = localNormSq;
            }
        }

        __syncthreads();

        // First warp reduces sum of all warp reductions
        if (warpId == 0)
        {
            static_assert(nWarps <= WarpSize, "Final warp reduction assumes at most WarpSize warps per block");

            highPrecision_t localDot = (lane < nWarps) ? warpDotSums[lane] : static_cast<highPrecision_t>(0);
            highPrecision_t localNormSq = (lane < nWarps) ? warpNormSqSums[lane] : static_cast<highPrecision_t>(0);

            warp_sum(localDot, localNormSq);

            if (lane == 0)
            {
                blockDotSums[blockIdx.x] = localDot;
                blockNormSqSums[blockIdx.x] = localNormSq;
            }
        }
    }

    __launch_bounds__(ReductionBlockSize, 1) static __global__ void dotProduct_stage2(
        const highPrecision_t *const ptrRestrict blockDotSums,
        const highPrecision_t *const ptrRestrict blockNormSqSums,
        const device::label_t nBlockSums)
    {
        constexpr device::label_t WarpSize = block::warp_size();
        constexpr device::label_t nWarps = ReductionBlockSize / WarpSize;

        const device::label_t tid = threadIdx.x;
        const device::label_t lane = tid & (WarpSize - 1);
        const device::label_t warpId = tid / WarpSize;

        __shared__ highPrecision_t warpDotSums[nWarps];
        __shared__ highPrecision_t warpNormSqSums[nWarps];

        highPrecision_t sumDot = static_cast<highPrecision_t>(0);
        highPrecision_t sumNormSq = static_cast<highPrecision_t>(0);

        for (device::label_t i = tid; i < nBlockSums; i += ReductionBlockSize)
        {
            sumDot += blockDotSums[i];
            sumNormSq += blockNormSqSums[i];
        }

        warp_sum(sumDot, sumNormSq);

        if (lane == 0)
        {
            warpDotSums[warpId] = sumDot;
            warpNormSqSums[warpId] = sumNormSq;
        }
        __syncthreads();

        if (warpId == 0)
        {
            sumDot = static_cast<highPrecision_t>(0);
            sumNormSq = static_cast<highPrecision_t>(0);

            for (device::label_t i = lane; i < nWarps; i += WarpSize)
            {
                sumDot += warpDotSums[i];
                sumNormSq += warpNormSqSums[i];
            }

            warp_sum(sumDot, sumNormSq);

            if (lane == 0)
            {
                dotProductResult = sumDot / velocitySetBase::scale_i<highPrecision_t>();
                phiNormSqResult = sumNormSq;
            }
        }
    }
}

#endif

template <const host::label_t blockSize>
__device__ __host__ [[nodiscard]] inline constexpr host::label_t ceilDiv(const host::label_t n) noexcept
{
    if constexpr (std::is_signed_v<host::label_t>)
    {
        if (n <= 0 || blockSize <= 0)
        {
            return 0;
        }
    }
    else
    {
        if (n == 0 || blockSize == 0)
        {
            return 0;
        }
    }
    return static_cast<host::label_t>(1) + (n - static_cast<host::label_t>(1)) / blockSize;
}

int main(const int argc, const char *const argv[])
{
    validateBoundaryConditions<BoundaryConditionCase>();

    const signalHandler sigint_manager;

    programControl programCtrl(argc, argv);

    const host::latticeMesh mesh(programCtrl);

    if (!((mesh.nDevices<axis::X>() * mesh.nDevices<axis::Y>() * mesh.nDevices<axis::Z>()) == programCtrl.deviceList().size()))
    {
        errorHandler::handle(runTime::error::INCORRECT_NUMBER_OF_GPUS);
        return 0;
    }

    if ((mesh.nDevices<axis::X>() > 1) || (mesh.nDevices<axis::Y>() > 1))
    {
        errorHandler::handle(runTime::error::INVALID_DEVICE_DECOMPOSITION);
        return 0;
    }

    VelocitySet::print();
    Collision::print();

    // Allocate the arrays on the device
    const ScalarField rho("rho", mesh, programCtrl);
    const VectorField U("U", mesh, programCtrl);
    const SymmericTensorField Pi("Pi", mesh, programCtrl);

    programCtrl.configure<VelocitySet::smem_alloc_size(), PREFER_L1>(kernel::momentBasedLBM);

    const KernelLauncher momentBasedLBM(mesh, programCtrl, rho, U, Pi);

    ObjectRegistry runTimeObjects(mesh, programCtrl, momentBasedLBM.devPtrs());
    TurbulenceStatistics turbulenceStats(mesh, programCtrl, momentBasedLBM.devPtrs());

    programCtrl.allsync();

    constexpr const bool do_test = false;
    {
        const host::label_t mesh_size = mesh.dimension<axis::X>() * mesh.dimension<axis::Y>() * mesh.dimension<axis::Z>();
        const host::label_t n_reduction_blocks = mesh_size / ReductionBlockSize;
        std::cout << "Mesh size: " << mesh_size << std::endl;
        std::cout << "Reduction block size: " << ReductionBlockSize << std::endl;
        std::cout << "Number of reduction blocks: " << n_reduction_blocks << std::endl;
        std::cout << "Calculated number of reduction blocks: " << ceilDiv<ReductionBlockSize>(mesh_size) << std::endl;
        std::cout << "Max resident threads: " << MaxResidentThreads << std::endl;
        std::cout << "Max resident reduction blocks: " << MaxResidentReductionBlocks << std::endl;
        if constexpr (do_test)
        {
            return 0;
        }
    }

    if (runTime::program_status.load() == runTime::GOOD)
    {
        RunTimeIO IO(mesh, programCtrl, rho, U, Pi, runTimeObjects, turbulenceStats);

#ifdef POD
        const host::label_t mesh_size = mesh.dimension<axis::X>() * mesh.dimension<axis::Y>() * mesh.dimension<axis::Z>();
        const host::label_t n_reduction_blocks = ceilDiv<ReductionBlockSize>(mesh_size);
        constexpr dim3 reductionBlock{static_cast<uint32_t>(ReductionBlockSize), 1, 1};
        const dim3 stage1Grid{static_cast<uint32_t>(n_reduction_blocks), 1, 1};
        auto &podStream = programCtrl.streams()[device::internalStreamID(0)];

        void *d_dotResult = nullptr;
        void *d_phiNormSq = nullptr;
        cudaGetSymbolAddress(&d_dotResult, dotProductResult);
        cudaGetSymbolAddress(&d_phiNormSq, phiNormSqResult);

        const device::ptrCollection<3, scalar_t> ptrs = runTimeObjects.UMean(0);
        const VectorField phi("phi", mesh, zeros<scalar_t, 3>(), programCtrl, true);

        kernel::launch<UPrimeInitialisationKernel>(
            mesh, podStream, momentBasedLBM.devPtrs()[0], ptrs, phi.ptr(0));

        const device::arrayBase<highPrecision_t> dotBlockSums(n_reduction_blocks, mesh, programCtrl);
        const device::arrayBase<highPrecision_t> normSqBlockSums(n_reduction_blocks, mesh, programCtrl);

        kernel::launch<dotProduct_stage1, 0, reductionBlock>(
            stage1Grid, podStream,
            U.ptr(0), ptrs, phi.ptr(0),
            dotBlockSums.ptr(0), normSqBlockSums.ptr(0));

        kernel::launch<dotProduct_stage2, 0, reductionBlock>(
            dim3{1, 1, 1}, podStream,
            dotBlockSums.ptr(0), normSqBlockSums.ptr(0),
            static_cast<device::label_t>(n_reduction_blocks));

        kernel::launch<updatePODMode>(
            mesh, podStream,
            U.ptr(0), ptrs, phi.ptr(0),
            static_cast<highPrecision_t>(0));

        programCtrl.streams().synchronize(device::internalStreamID(0));
#endif

        for (programCtrl.timeStep() = programCtrl.latestTime(); programCtrl.end(); programCtrl.timeStep()++)
        {
            // Do the run-time IO
            if (programCtrl.print(programCtrl.timeStep()))
            {
                std::cout << "Time: " << programCtrl.timeStep() << std::endl;
            }

            // Checkpoint
            if constexpr (BoundaryConditionCase::save())
            {
                if (programCtrl.save(programCtrl.timeStep()))
                {
                    IO.save<postProcess::LBMBin>();

#ifdef POD
                    phi.template save<postProcess::LBMBin>(IO.buffer(), programCtrl.timeStep());
#endif
                }
            }

            // Main kernel launch
            momentBasedLBM.launch();

            // Evaluate the run-time function objects
            if constexpr (BoundaryConditionCase::save())
            {
                runTimeObjects.calculate();
                turbulenceStats.calculate();
            }

#ifdef POD
            kernel::launch<dotProduct_stage1, 0, reductionBlock>(
                stage1Grid, podStream,
                U.ptr(0), ptrs, phi.ptr(0),
                dotBlockSums.ptr(0), normSqBlockSums.ptr(0));

            kernel::launch<dotProduct_stage2, 0, reductionBlock>(
                dim3{1, 1, 1}, podStream,
                dotBlockSums.ptr(0), normSqBlockSums.ptr(0),
                static_cast<device::label_t>(n_reduction_blocks));

            const highPrecision_t eta_i =
                static_cast<highPrecision_t>(1) /
                static_cast<highPrecision_t>(programCtrl.timeStep() - programCtrl.latestTime() + 1);

            kernel::launch<updatePODMode>(
                mesh, podStream,
                U.ptr(0), ptrs, phi.ptr(0), eta_i);
#endif
        }

        programCtrl.allsync();

        // std::cout << "dotProduct history:" << std::endl;
        // for (std::size_t i = 0; i < dotProducts.size(); i++)
        // {
        //     std::cout << dotProducts[i] << std::endl;
        // }
        // std::cout << std::endl;

        // std::cout << "normSq history:" << std::endl;
        // for (std::size_t i = 0; i < norms.size(); i++)
        // {
        //     std::cout << norms[i] << std::endl;
        // }
    }

    return 0;
}

#endif