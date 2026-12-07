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
    Definition of velocity profiles for boundary conditions

Namespace
    LBM

SourceFiles
    velocityProfiles.cuh

\*---------------------------------------------------------------------------*/

#ifndef __MBLBM_VELOCITYPROFILES_CUH
#define __MBLBM_VELOCITYPROFILES_CUH

namespace LBM
{
    struct velocityBoundaryCondition
    {
        template <const axis::type alpha, const int Direction>
        deviceFunctionReturnType static inline constexpr scalar_t selectU() noexcept
        {
            if constexpr (Direction == 0)
            {
                return device::U_West[alpha];
            }
            else if constexpr (Direction == 1)
            {
                return device::U_East[alpha];
            }
            else if constexpr (Direction == 2)
            {
                return device::U_North[alpha];
            }
            else if constexpr (Direction == 3)
            {
                return device::U_South[alpha];
            }
            else if constexpr (Direction == 4)
            {
                return device::U_Back[alpha];
            }
            else if constexpr (Direction == 5)
            {
                return device::U_Front[alpha];
            }
            else
            {
                static_assert(Direction >= 0 && Direction < 6, "invalid boundary direction");
            }
        }

        /**
         * @brief Branchless computation of the velocity component based on the boundary
         * @tparam alpha The axis direction (X, Y or Z)
         * @param[in] boundarySwitches Switches indicating active boundary conditions
         * @param[in] n_boundaries Number of active boundaries
         * @return Velocity component value
         **/
        // template <const axis::type alpha, const int... Directions>
        // deviceFunctionReturnType static inline constexpr scalar_t apply(const symmetricTensor &boundarySwitches, const scalar_t n_boundaries) noexcept
        // {
        //     axis::assertions::validate<alpha, axis::NOT_NULL>();

        //     return ((boundarySwitches[Directions] * selectU<alpha, Directions>()) + ... + scalar_t{0}) / n_boundaries;
        // }

        template <const bool PX, const bool PY, const bool PZ>
        deviceHostFunctionReturnType inline consteval host::label_t num_boundaries() noexcept
        {
            return (!PX ? 2u : 0u) + (!PY ? 2u : 0u) + (!PZ ? 2u : 0u);
        }

        template <const bool PX, const bool PY, const bool PZ>
        deviceHostFunctionReturnType constexpr thread::array<host::label_t, num_boundaries<PX, PY, PZ>()> makeBoundaryIndexPairs() noexcept
        {
            constexpr std::size_t N = num_boundaries<PX, PY, PZ>();

            constexpr const integralConstant<host::label_t, 0> v;

            thread::array<host::label_t, N> arr(v);
            std::size_t i = 0;
            if constexpr (!PX)
            {
                arr[i++] = 0;
                arr[i++] = 1;
            }
            if constexpr (!PY)
            {
                arr[i++] = 2;
                arr[i++] = 3;
            }
            if constexpr (!PZ)
            {
                arr[i++] = 4;
                arr[i++] = 5;
            }
            return arr;
        }

        template <const axis::type alpha, const bool PX, const bool PY, const bool PZ>
        deviceFunctionReturnType static inline constexpr scalar_t apply(
            const thread::array<scalar_t, num_boundaries<PX, PY, PZ>()> &boundarySwitches,
            const scalar_t n_boundaries) noexcept
        {
            return apply_impl<alpha, PX, PY, PZ>(
                std::make_index_sequence<num_boundaries<PX, PY, PZ>()>{},
                boundarySwitches, n_boundaries);
        }

    private:
        template <const axis::type alpha, const bool PX, const bool PY, const bool PZ, const std::size_t... Is>
        deviceFunctionReturnType static inline constexpr scalar_t
        apply_impl(
            const std::index_sequence<Is...> &,
            const thread::array<scalar_t, sizeof...(Is)> &boundarySwitches,
            const scalar_t n_boundaries) noexcept
        {
            axis::assertions::validate<alpha, axis::NOT_NULL>();

            // dirs[Is] is the *original* direction number for packed slot Is.
            // boundarySwitches is indexed by packed slot; selectU by original number.
            constexpr auto dirs = makeBoundaryIndexPairs<PX, PY, PZ>();

            return ((boundarySwitches[Is] * selectU<alpha, static_cast<int>(dirs[Is])>()) + ... + scalar_t{0}) / n_boundaries;
        }

        template <const bool PX, const bool PY, const bool PZ>
        deviceHostFunctionReturnType static inline constexpr void apply(
            momentsArray &moments,
            const thread::array<scalar_t, num_boundaries<PX, PY, PZ>()> &bs,
            const scalar_t n_boundaries) noexcept
        {
            moments[axis::index<axis::X>()] = apply<axis::X, PX, PY, PZ>(bs, n_boundaries);
            moments[axis::index<axis::Y>()] = apply<axis::Y, PX, PY, PZ>(bs, n_boundaries);
            moments[axis::index<axis::Z>()] = apply<axis::Z, PX, PY, PZ>(bs, n_boundaries);
        }

        // template <const int... Directions>
        // __device__ static inline constexpr void apply(momentsArray &moments, const symmetricTensor &boundarySwitches, const scalar_t n_boundaries) noexcept
        // {
        //     moments[axis::index<axis::X>()] = apply<axis::X, Directions...>(boundarySwitches, n_boundaries);
        //     moments[axis::index<axis::Y>()] = apply<axis::Y, Directions...>(boundarySwitches, n_boundaries);
        //     moments[axis::index<axis::Z>()] = apply<axis::Z, Directions...>(boundarySwitches, n_boundaries);
        // }
    };

    struct topHat
    {
    public:
        deviceFunctionReturnType static inline constexpr scalar_t profile(const scalar_t r, const scalar_t L, const scalar_t sigma) noexcept
        {
            return (math::erf((L - static_cast<scalar_t>(2) * r) / (static_cast<scalar_t>(2) * math::sqrt(sigma))) + math::erf((L + static_cast<scalar_t>(2) * r) / (static_cast<scalar_t>(2) * math::sqrt(sigma)))) / (static_cast<scalar_t>(2) * math::erf(L / (static_cast<scalar_t>(2) * math::sqrt(sigma))));
        }

        deviceFunctionReturnType static inline constexpr scalar_t profile(const scalar_t r) noexcept
        {
            return profile(r, device::L_char, device::sigma);
        }

        deviceFunctionReturnType static inline constexpr scalar_t radial_derivative(const scalar_t r, const scalar_t L, const scalar_t sigma) noexcept
        {
            return -(exp(-math::pow<2>(L - (static_cast<scalar_t>(2) * r)) / (static_cast<scalar_t>(4) * sigma)) - exp(-math::pow<2>(L + (static_cast<scalar_t>(2) * r)) / (static_cast<scalar_t>(4) * sigma))) / (math::sqrt(sigma) * math::constants::sqrtpi<scalar_t>() * erf(L / (static_cast<scalar_t>(2) * math::sqrt(sigma))));
        }

        deviceFunctionReturnType static inline constexpr scalar_t radial_derivative(const scalar_t r) noexcept
        {
            return radial_derivative(r, device::L_char, device::sigma);
        }
    };

    struct constant
    {
        template <const axis::type alpha>
        deviceFunctionReturnType static inline constexpr scalar_t profile(
            const symmetricTensor &boundarySwitches,
            const scalar_t n_boundaries) noexcept
        {
            axis::assertions::validate<alpha, axis::NOT_NULL>();

            // Calculate the boundary velocity value
            return ((boundarySwitches[0] * device::U_West[alpha]) +
                    (boundarySwitches[1] * device::U_East[alpha]) +
                    (boundarySwitches[2] * device::U_North[alpha]) +
                    (boundarySwitches[3] * device::U_South[alpha]) +
                    (boundarySwitches[4] * device::U_Back[alpha]) +
                    (boundarySwitches[5] * device::U_Front[alpha])) /
                   n_boundaries;
        }

        template <class NormalVector>
        __device__ static inline constexpr void profile(const NormalVector &boundaryNormal, momentsArray &moments) noexcept
        {
            // Wall velocities
            const scalar_t nBoundaries = boundaryNormal.template countBoundaries<scalar_t>();
            const symmetricTensor boundarySwitches = {
                boundaryNormal.template isWest<scalar_t>(),
                boundaryNormal.template isEast<scalar_t>(),
                boundaryNormal.template isNorth<scalar_t>(),
                boundaryNormal.template isSouth<scalar_t>(),
                boundaryNormal.template isBack<scalar_t>(),
                boundaryNormal.template isFront<scalar_t>()};
            moments[axis::index<axis::X>()] = profile<axis::X>(boundarySwitches, nBoundaries);
            moments[axis::index<axis::Y>()] = profile<axis::Y>(boundarySwitches, nBoundaries);
            moments[axis::index<axis::Z>()] = profile<axis::Z>(boundarySwitches, nBoundaries);
        }
    };

    struct noSlip
    {
        deviceFunctionReturnType static inline constexpr scalar_t profile() noexcept
        {
            return static_cast<scalar_t>(0);
        }

        __device__ static inline constexpr void profile(momentsArray &moments) noexcept
        {
            moments[axis::index<axis::X>()] = static_cast<scalar_t>(0);
            moments[axis::index<axis::Y>()] = static_cast<scalar_t>(0);
            moments[axis::index<axis::Z>()] = static_cast<scalar_t>(0);
        }
    };

    struct nonEquilibrium
    {
        template <class NormalVector>
        __device__ static inline constexpr void profile(
            momentsArray &moments,
            const NormalVector &boundaryNormal,
            const blockSharedBuffer &sharedBuffer,
            const device::label_t tidInterior) noexcept
        {
            // Now get density and the velocities from the interior
            const scalar_t Ux_interior = sharedBuffer[idxShared<1>(tidInterior)];
            const scalar_t Uy_interior = sharedBuffer[idxShared<2>(tidInterior)];
            const scalar_t Uz_interior = sharedBuffer[idxShared<3>(tidInterior)];

            // Branchless boundary condition implementation
            const scalar_t not_x_boundary = static_cast<scalar_t>(!(boundaryNormal.template isWest<bool>() || boundaryNormal.template isEast<bool>()));
            const scalar_t not_y_boundary = static_cast<scalar_t>(!(boundaryNormal.template isSouth<bool>() || boundaryNormal.template isNorth<bool>()));
            const scalar_t not_z_boundary = static_cast<scalar_t>(!(boundaryNormal.template isBack<bool>() || boundaryNormal.template isFront<bool>()));

            const scalar_t x_normal = static_cast<scalar_t>(boundaryNormal.template isWest<int8_t>() - boundaryNormal.template isEast<int8_t>());
            const scalar_t y_normal = static_cast<scalar_t>(boundaryNormal.template isSouth<int8_t>() - boundaryNormal.template isNorth<int8_t>());
            const scalar_t z_normal = static_cast<scalar_t>(boundaryNormal.template isBack<int8_t>() - boundaryNormal.template isFront<int8_t>());

            // The x derivative is positive if West wall. Subtract if East.
            const scalar_t dUxdx = (Ux_interior - moments[axis::index<axis::X>()]) * x_normal * not_y_boundary * not_z_boundary;
            const scalar_t dUydx = (Uy_interior - moments[axis::index<axis::Y>()]) * x_normal * not_y_boundary * not_z_boundary;
            const scalar_t dUzdx = (Uz_interior - moments[axis::index<axis::Z>()]) * x_normal * not_y_boundary * not_z_boundary;

            const scalar_t dUxdy = (Ux_interior - moments[axis::index<axis::X>()]) * y_normal * not_x_boundary * not_z_boundary;
            const scalar_t dUydy = (Uy_interior - moments[axis::index<axis::Y>()]) * y_normal * not_x_boundary * not_z_boundary;
            const scalar_t dUzdy = (Uz_interior - moments[axis::index<axis::Z>()]) * y_normal * not_x_boundary * not_z_boundary;

            const scalar_t dUxdz = (Ux_interior - moments[axis::index<axis::X>()]) * z_normal * not_x_boundary * not_y_boundary;
            const scalar_t dUydz = (Uy_interior - moments[axis::index<axis::Y>()]) * z_normal * not_x_boundary * not_y_boundary;
            const scalar_t dUzdz = (Uz_interior - moments[axis::index<axis::Z>()]) * z_normal * not_x_boundary * not_y_boundary;

            // No-slip wall (velocity gradient)
            moments[axis::index<axis::X, axis::X>()] = (moments[axis::index<axis::X>()] * moments[axis::index<axis::X>()]) - (device::tau * velocitySetBase::cs2<scalar_t, 2>() * dUxdx);
            moments[axis::index<axis::X, axis::Y>()] = (moments[axis::index<axis::X>()] * moments[axis::index<axis::Y>()]) - (device::tau * velocitySetBase::cs2<scalar_t>() * (dUxdy + dUydx));
            moments[axis::index<axis::X, axis::Z>()] = (moments[axis::index<axis::X>()] * moments[axis::index<axis::Z>()]) - (device::tau * velocitySetBase::cs2<scalar_t>() * (dUxdz + dUzdx));
            moments[axis::index<axis::Y, axis::Y>()] = (moments[axis::index<axis::Y>()] * moments[axis::index<axis::Y>()]) - (device::tau * velocitySetBase::cs2<scalar_t, 2>() * dUydy);
            moments[axis::index<axis::Y, axis::Z>()] = (moments[axis::index<axis::Y>()] * moments[axis::index<axis::Z>()]) - (device::tau * velocitySetBase::cs2<scalar_t>() * (dUydz + dUzdy));
            moments[axis::index<axis::Z, axis::Z>()] = (moments[axis::index<axis::Z>()] * moments[axis::index<axis::Z>()]) - (device::tau * velocitySetBase::cs2<scalar_t, 2>() * dUzdz);
        }
    };

    struct Blasius
    {
    private:
        template <typename T>
        deviceFunctionReturnType static inline consteval T tau() noexcept
        {
            return static_cast<T>(0.33205733621251470877311362528416793793439865112305);
        }

        template <typename T>
        deviceFunctionReturnType static inline consteval T alpha() noexcept
        {
            return static_cast<T>(0.43208935165582673665340962543268688023090362548828);
        }

        template <typename T>
        deviceFunctionReturnType static inline consteval T alphaSq() noexcept
        {
            return math::constexpr_pow<2, T, alpha<double>()>();
        }

        template <typename T>
        deviceFunctionReturnType static inline consteval T coeff_1() noexcept
        {
            return static_cast<T>(tau<double>() - ((static_cast<double>(2) * alpha<double>()) / math::constants::sqrtpi<double>()));
        }

        template <typename T>
        deviceFunctionReturnType static inline consteval T coeff_2() noexcept
        {
            return static_cast<T>(((static_cast<double>(4) * math::constexpr_pow<3, double, alpha<double>()>()) / math::constants::sqrtpi<double>()) - (static_cast<double>(2) * tau<double>() * alphaSq<double>()));
        }

    public:
        deviceFunctionReturnType static inline constexpr scalar_t profile(const scalar_t r) noexcept
        {
            return math::erf(alpha<scalar_t>() * r) + (r * math::exp(-alphaSq<scalar_t>() * math::pow<2>(r)) * coeff_1<scalar_t>());
        }

        deviceFunctionReturnType static inline constexpr scalar_t radial_derivative(const scalar_t r) noexcept
        {
            return math::exp(alphaSq<scalar_t>() * math::pow<2>(r)) * ((math::pow<2>(r) * coeff_2<scalar_t>()) + tau<scalar_t>());
        }
    };
}

#endif