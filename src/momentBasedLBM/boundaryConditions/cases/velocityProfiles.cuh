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
    /**
     * @brief A struct that provides methods to apply velocity boundary conditions based on the specified axes and boundary switches.
     **/
    struct velocityBoundaryCondition
    {
    private:
        /**
         * @brief Calculates the number of boundaries based on the specified axes (periodic_x, periodic_y, periodic_z).
         * @tparam periodic_x Whether the X-axis is periodic (true) or not (false)
         * @tparam periodic_y Whether the Y-axis is periodic (true) or not (false)
         * @tparam periodic_z Whether the Z-axis is periodic (true) or not (false)
         * @return The number of boundaries based on the specified axes.
         **/
        template <const bool periodic_x, const bool periodic_y, const bool periodic_z>
        deviceHostFunctionReturnType static inline consteval host::label_t num_boundaries() noexcept
        {
            return (!periodic_x ? static_cast<host::label_t>(2) : static_cast<host::label_t>(0)) + (!periodic_y ? static_cast<host::label_t>(2) : static_cast<host::label_t>(0)) + (!periodic_z ? static_cast<host::label_t>(2) : static_cast<host::label_t>(0));
        }

        /**
         * @brief Selects the boundary switch value for a given boundary direction from a boundary normal.
         */
        template <const int Direction, class NormalVector>
        deviceHostFunctionReturnType static inline constexpr scalar_t selectBoundarySwitch(const NormalVector &boundaryNormal) noexcept
        {
            if constexpr (Direction == 0)
            {
                return boundaryNormal.template isWest<scalar_t>();
            }
            else if constexpr (Direction == 1)
            {
                return boundaryNormal.template isEast<scalar_t>();
            }
            else if constexpr (Direction == 2)
            {
                return boundaryNormal.template isNorth<scalar_t>();
            }
            else if constexpr (Direction == 3)
            {
                return boundaryNormal.template isSouth<scalar_t>();
            }
            else if constexpr (Direction == 4)
            {
                return boundaryNormal.template isBack<scalar_t>();
            }
            else if constexpr (Direction == 5)
            {
                return boundaryNormal.template isFront<scalar_t>();
            }
            else
            {
                static_assert(Direction >= 0 && Direction < 6, "invalid boundary direction");
            }
        }

        /**
         * @brief Generates an array of boundary switches based on the specified axes (periodic_x, periodic_y, periodic_z) and a boundary normal.
         **/
        template <const bool periodic_x, const bool periodic_y, const bool periodic_z, const host::label_t... Is, class NormalVector>
        deviceHostFunctionReturnType static inline constexpr thread::array<scalar_t, sizeof...(Is)> makeBoundarySwitches_impl(const std::index_sequence<Is...> &, const NormalVector &boundaryNormal) noexcept
        {
            return thread::array<scalar_t, sizeof...(Is)>{selectBoundarySwitch<static_cast<int>(makeBoundaryIndexPairs<periodic_x, periodic_y, periodic_z>()[Is])>(boundaryNormal)...};
        }

        /**
         * @brief Generates an array of boundary switches based on the specified axes (periodic_x, periodic_y, periodic_z) and a boundary normal.
         **/
        template <const bool periodic_x, const bool periodic_y, const bool periodic_z, class NormalVector>
        deviceHostFunctionReturnType static inline constexpr thread::array<scalar_t, num_boundaries<periodic_x, periodic_y, periodic_z>()> makeBoundarySwitches(const NormalVector &boundaryNormal) noexcept
        {
            return makeBoundarySwitches_impl<periodic_x, periodic_y, periodic_z>(std::make_index_sequence<num_boundaries<periodic_x, periodic_y, periodic_z>()>{}, boundaryNormal);
        }

        /**
         * @brief Selects the appropriate velocity component based on the specified axis and boundary direction.
         * @tparam alpha The axis direction (X, Y, or Z)
         * @tparam Direction The boundary direction (0: West, 1: East, 2: North, 3: South, 4: Back, 5: Front)
         * @return The selected velocity component for the specified axis and boundary direction.
         **/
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
         * @brief Generates an array of boundary index pairs based on the specified axes (periodic_x, periodic_y, periodic_z).
         * @tparam periodic_x Whether the X-axis is periodic (true) or not (false)
         * @tparam periodic_y Whether the Y-axis is periodic (true) or not (false)
         * @tparam periodic_z Whether the Z-axis is periodic (true) or not (false)
         * @return An array of boundary index pairs based on the specified axes.
         **/
        template <const bool periodic_x, const bool periodic_y, const bool periodic_z>
        deviceHostFunctionReturnType static inline constexpr thread::array<host::label_t, num_boundaries<periodic_x, periodic_y, periodic_z>()> makeBoundaryIndexPairs() noexcept
        {
            constexpr host::label_t N = num_boundaries<periodic_x, periodic_y, periodic_z>();

            constexpr const integralConstant<host::label_t, 0> v;

            thread::array<host::label_t, N> arr(v);
            host::label_t i = 0;
            if constexpr (!periodic_x)
            {
                arr[i++] = 0;
                arr[i++] = 1;
            }
            if constexpr (!periodic_y)
            {
                arr[i++] = 2;
                arr[i++] = 3;
            }
            if constexpr (!periodic_z)
            {
                arr[i++] = 4;
                arr[i++] = 5;
            }
            return arr;
        }

        /**
         * @brief Applies the velocity boundary condition for a specific axis and set of periodicity flags.
         * @tparam alpha The axis direction (X, Y, or Z)
         * @tparam periodic_x Whether the X-axis is periodic (true) or not (false)
         * @tparam periodic_y Whether the Y-axis is periodic (true) or not (false)
         * @tparam periodic_z Whether the Z-axis is periodic (true) or not (false)
         * @tparam Is A parameter pack representing the indices of the boundary switches
         * @param[in] boundarySwitches An array of boundary switches indicating which boundaries are active
         * @param[in] N The total number of active boundaries
         * @return The calculated velocity component for the specified axis and boundary switches.
         **/
        template <const axis::type alpha, const bool periodic_x, const bool periodic_y, const bool periodic_z, const host::label_t... Is>
        deviceFunctionReturnType static inline constexpr scalar_t apply_impl(
            const std::index_sequence<Is...> &,
            const thread::array<scalar_t, sizeof...(Is)> &boundarySwitches,
            const scalar_t N) noexcept
        {
            axis::assertions::validate<alpha, axis::NOT_NULL>();

            return ((boundarySwitches[Is] * selectU<alpha, static_cast<int>(makeBoundaryIndexPairs<periodic_x, periodic_y, periodic_z>()[Is])>()) + ... + scalar_t{0}) / N;
        }

        /**
         * @brief Applies the velocity boundary condition for all axes (X, Y, Z) based on the specified periodicity flags and boundary switches.
         * @tparam periodic_x Whether the X-axis is periodic (true) or not (false)
         * @tparam periodic_y Whether the Y-axis is periodic (true) or not (false)
         * @tparam periodic_z Whether the Z-axis is periodic (true) or not (false)
         * @param[out] moments Moment array (rho, U, Pi)
         * @param[in] boundarySwitches An array of boundary switches indicating which boundaries are active
         * @param[in] N The total number of active boundaries
         **/
        template <const bool periodic_x, const bool periodic_y, const bool periodic_z>
        deviceHostFunctionReturnType static inline constexpr void apply(
            momentsArray &moments,
            const thread::array<scalar_t, num_boundaries<periodic_x, periodic_y, periodic_z>()> &boundarySwitches,
            const scalar_t N) noexcept
        {
            moments[axis::index<axis::X>()] = apply<axis::X, periodic_x, periodic_y, periodic_z>(boundarySwitches, N);
            moments[axis::index<axis::Y>()] = apply<axis::Y, periodic_x, periodic_y, periodic_z>(boundarySwitches, N);
            moments[axis::index<axis::Z>()] = apply<axis::Z, periodic_x, periodic_y, periodic_z>(boundarySwitches, N);
        }

    public:
        /**
         * @brief Applies the velocity boundary condition for a specific axis and set of periodicity flags based on the provided boundary switches and number of active boundaries.
         * @tparam alpha The axis direction (X, Y, or Z)
         * @tparam periodic_x Whether the X-axis is periodic (true) or not (false)
         * @tparam periodic_y Whether the Y-axis is periodic (true) or not (false)
         * @tparam periodic_z Whether the Z-axis is periodic (true) or not (false)
         * @param[in] boundarySwitches An array of boundary switches indicating which boundaries are active
         * @param[in] N The total number of active boundaries
         * @return The calculated velocity component for the specified axis and boundary switches.
         **/
        template <const axis::type alpha, const bool periodic_x, const bool periodic_y, const bool periodic_z>
        deviceFunctionReturnType static inline constexpr scalar_t apply(
            const thread::array<scalar_t, num_boundaries<periodic_x, periodic_y, periodic_z>()> &boundarySwitches,
            const scalar_t N) noexcept
        {
            return apply_impl<alpha, periodic_x, periodic_y, periodic_z>(std::make_index_sequence<num_boundaries<periodic_x, periodic_y, periodic_z>()>{}, boundarySwitches, N);
        }

        /**
         * @brief Applies the velocity boundary condition for all axes (X, Y, Z) given a boundary normal.
         * @tparam periodic_x Whether the X-axis is periodic
         * @tparam periodic_y Whether the Y-axis is periodic
         * @tparam periodic_z Whether the Z-axis is periodic
         * @param[in] boundaryNormal The boundary normal describing which walls are active
         * @param[out] moments Moment array (rho, U, Pi)
         */
        template <const bool periodic_x, const bool periodic_y, const bool periodic_z, class NormalVector>
        deviceHostFunctionReturnType static inline constexpr void apply(
            const NormalVector &boundaryNormal,
            momentsArray &moments) noexcept
        {
            apply<periodic_x, periodic_y, periodic_z>(moments, makeBoundarySwitches<periodic_x, periodic_y, periodic_z>(boundaryNormal), boundaryNormal.template countBoundaries<scalar_t>());
        }
    };

    /**
     * @brief A struct that provides methods to calculate the top-hat velocity profile and its radial derivative based on the radial distance, characteristic length, and standard deviation.
     **/
    struct topHat
    {
    public:
        /**
         * @brief Calculates the top-hat velocity profile based on the radial distance, characteristic length, and standard deviation.
         * @param[in] r The radial distance from the center of the profile
         * @param[in] L The characteristic length of the profile
         * @param[in] sigma The standard deviation of the profile
         * @return The calculated velocity profile value at the specified radial distance
         **/
        deviceFunctionReturnType static inline constexpr scalar_t apply(const scalar_t r, const scalar_t L, const scalar_t sigma) noexcept
        {
            return (math::erf((L - static_cast<scalar_t>(2) * r) / (static_cast<scalar_t>(2) * math::sqrt(sigma))) + math::erf((L + static_cast<scalar_t>(2) * r) / (static_cast<scalar_t>(2) * math::sqrt(sigma)))) / (static_cast<scalar_t>(2) * math::erf(L / (static_cast<scalar_t>(2) * math::sqrt(sigma))));
        }

        /**
         * @brief Calculates the top-hat velocity profile based on the radial distance, using default characteristic length and standard deviation values.
         * @param[in] r The radial distance from the center of the profile
         * @return The calculated velocity profile value at the specified radial distance
         **/
        deviceFunctionReturnType static inline constexpr scalar_t apply(const scalar_t r) noexcept
        {
            return apply(r, device::L_char, device::sigma);
        }

        /**
         * @brief Calculates the radial derivative of the top-hat velocity profile based on the radial distance, characteristic length, and standard deviation.
         * @param[in] r The radial distance from the center of the profile
         * @param[in] L The characteristic length of the profile
         * @param[in] sigma The standard deviation of the profile
         * @return The calculated radial derivative of the velocity profile at the specified radial distance
         **/
        deviceFunctionReturnType static inline constexpr scalar_t radial_derivative(const scalar_t r, const scalar_t L, const scalar_t sigma) noexcept
        {
            return -(exp(-math::pow<2>(L - (static_cast<scalar_t>(2) * r)) / (static_cast<scalar_t>(4) * sigma)) - exp(-math::pow<2>(L + (static_cast<scalar_t>(2) * r)) / (static_cast<scalar_t>(4) * sigma))) / (math::sqrt(sigma) * math::constants::sqrtpi<scalar_t>() * erf(L / (static_cast<scalar_t>(2) * math::sqrt(sigma))));
        }

        /**
         * @brief Calculates the radial derivative of the top-hat velocity profile based on the radial distance, using default characteristic length and standard deviation values.
         * @param[in] r The radial distance from the center of the profile
         * @return The calculated radial derivative of the velocity profile at the specified radial distance
         **/
        deviceFunctionReturnType static inline constexpr scalar_t radial_derivative(const scalar_t r) noexcept
        {
            return radial_derivative(r, device::L_char, device::sigma);
        }
    };

    /**
     * @brief A struct that provides methods to apply no-slip boundary conditions, setting the velocity components to zero at the boundary.
     **/
    struct noSlip
    {
        /**
         * @brief Returns the velocity profile value for no-slip boundary conditions, which is always zero.
         * @return The velocity profile value for no-slip boundary conditions (always zero)
         **/
        deviceFunctionReturnType static inline consteval scalar_t apply() noexcept
        {
            return static_cast<scalar_t>(0);
        }

        /**
         * @brief Applies the no-slip boundary condition to the moments array, setting the velocity components to zero.
         * @param[out] moments Moment array (rho, U, Pi)
         **/
        __device__ static inline constexpr void apply(momentsArray &moments) noexcept
        {
            moments[axis::index<axis::X>()] = static_cast<scalar_t>(0);
            moments[axis::index<axis::Y>()] = static_cast<scalar_t>(0);
            moments[axis::index<axis::Z>()] = static_cast<scalar_t>(0);
        }
    };

    /**
     * @brief A struct that provides methods to calculate the Blasius velocity profile and its radial derivative based on the radial distance.
     **/
    struct Blasius
    {
    private:
        /**
         * @brief Returns the wall shear for the Blasius profile
         * @tparam T The data type for the calculation (e.g., float, double)
         * @return The wall shear value for the Blasius profile
         **/
        template <typename T>
        deviceFunctionReturnType static inline consteval T tau() noexcept
        {
            return static_cast<T>(0.33205733621251470877311362528416793793439865112305);
        }

        /**
         * @brief Returns the decay constant for the Blasius profile
         * @tparam T The data type for the calculation (e.g., float, double)
         * @return The decay constant for the Blasius profile
         **/
        template <typename T>
        deviceFunctionReturnType static inline consteval T alpha() noexcept
        {
            return static_cast<T>(0.43208935165582673665340962543268688023090362548828);
        }

        /**
         * @brief Returns the square of the decay constant for the Blasius profile
         * @tparam T The data type for the calculation (e.g., float, double)
         * @return The square of the decay constant for the Blasius profile
         **/
        template <typename T>
        deviceFunctionReturnType static inline consteval T alphaSq() noexcept
        {
            return math::constexpr_pow<2, T, alpha<double>()>();
        }

        /**
         * @brief Calculates the first coefficient for the Blasius profile based on the wall shear and decay constant.
         * @tparam T The data type for the calculation (e.g., float, double)
         * @return The first coefficient for the Blasius profile
         **/
        template <typename T>
        deviceFunctionReturnType static inline consteval T coeff_1() noexcept
        {
            return static_cast<T>(tau<double>() - ((static_cast<double>(2) * alpha<double>()) / math::constants::sqrtpi<double>()));
        }

        /**
         * @brief Calculates the second coefficient for the Blasius profile based on the wall shear and decay constant.
         * @tparam T The data type for the calculation (e.g., float, double)
         * @return The second coefficient for the Blasius profile
         **/
        template <typename T>
        deviceFunctionReturnType static inline consteval T coeff_2() noexcept
        {
            return static_cast<T>(((static_cast<double>(4) * math::constexpr_pow<3, double, alpha<double>()>()) / math::constants::sqrtpi<double>()) - (static_cast<double>(2) * tau<double>() * alphaSq<double>()));
        }

    public:
        /**
         * @brief Calculates the velocity profile for the Blasius solution.
         * @tparam T The data type for the calculation (e.g., float, double)
         * @param r The radial position
         * @return The velocity profile value
         **/
        deviceFunctionReturnType static inline constexpr scalar_t apply(const scalar_t r) noexcept
        {
            return math::erf(alpha<scalar_t>() * r) + (r * math::exp(-alphaSq<scalar_t>() * math::pow<2>(r)) * coeff_1<scalar_t>());
        }

        /**
         * @brief Calculates the radial derivative of the Blasius velocity profile.
         * @tparam T The data type for the calculation (e.g., float, double)
         * @param r The radial position
         * @return The radial derivative of the velocity profile
         **/
        deviceFunctionReturnType static inline constexpr scalar_t radial_derivative(const scalar_t r) noexcept
        {
            return math::exp(alphaSq<scalar_t>() * math::pow<2>(r)) * ((math::pow<2>(r) * coeff_2<scalar_t>()) + tau<scalar_t>());
        }
    };
}

#endif