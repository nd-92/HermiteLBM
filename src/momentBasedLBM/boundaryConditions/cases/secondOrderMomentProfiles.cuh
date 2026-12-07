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

    You should have received a coperiodic_y of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.

Description
    Definition of second-order moment profiles for boundary conditions

Namespace
    LBM

SourceFiles
    secondOrderMomentProfiles.cuh

\*---------------------------------------------------------------------------*/

#ifndef __MBLBM_SECONDORDERMOMENTPROFILES_CUH
#define __MBLBM_SECONDORDERMOMENTPROFILES_CUH

namespace LBM
{
    struct equilibrium
    {
        /**
         * @brief Calculates the equilibrium moment for a given pair of axes (alpha, beta)
         * @tparam alpha The first axis direction (X, Y or Z)
         * @tparam beta The second axis direction (X, Y or Z)
         * @param[in] moments Moment array (rho, U, Pi)
         * @return The equilibrium moment for the specified axes
         **/
        template <const axis::type alpha, const axis::type beta>
        deviceFunctionReturnType static inline constexpr scalar_t equilibrium_moment_impl(const momentsArray &moments) noexcept
        {
            return moments[axis::index<alpha>()] * moments[axis::index<beta>()];
        }

        /**
         * @brief Calculates the equilibrium moment for a given pair of axes (alpha, beta) and updates the moments array
         * @tparam alpha The first axis direction (X, Y or Z)
         * @tparam beta The second axis direction (X, Y or Z)
         * @param[out] moments Moment array (rho, U, Pi)
         **/
        template <const axis::type alpha, const axis::type beta>
        __device__ static inline constexpr void equilibrium_moment(momentsArray &moments) noexcept
        {
            moments[axis::index<alpha, beta>()] = equilibrium_moment_impl<alpha, beta>(moments);
        }

        /**
         * @brief Calculates the equilibrium moments for all pairs of axes (X, Y, Z) and updates the moments array
         * @param[out] moments Moment array (rho, U, Pi)
         **/
        __device__ static inline constexpr void apply(momentsArray &moments) noexcept
        {
            equilibrium_moment<axis::X, axis::X>(moments);
            equilibrium_moment<axis::X, axis::Y>(moments);
            equilibrium_moment<axis::X, axis::Z>(moments);
            equilibrium_moment<axis::Y, axis::Y>(moments);
            equilibrium_moment<axis::Y, axis::Z>(moments);
            equilibrium_moment<axis::Z, axis::Z>(moments);
        }
    };

    /**
     * @brief A struct that provides methods to apply non-equilibrium boundary conditions, calculating the velocity gradients based on the interior moments and applying them to the boundary moments.
     **/
    struct nonEquilibrium
    {
        /**
         * @brief Calculates the non-equilibrium velocity profile for a specific axis based on the provided boundary normal, shared buffer, and interior thread ID.
         * @tparam NormalVector The type of the boundary normal vector
         * @param[out] moments Moment array (rho, U, Pi)
         * @param[in] boundaryNormal Normal vector information at the boundary node
         * @param[in] sharedBuffer Shared memory array containing moment data
         * @param[in] tidInterior The thread ID of the interior point corresponding to the boundary
         **/
        template <class NormalVector>
        __device__ static inline constexpr void apply(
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
}

#endif