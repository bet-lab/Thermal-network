from thermal_network import constant as c
from thermal_network import weather as wd

# 1. Imports and Setup
# from .import constant as c  # relative import (for package)
# from .import location as loc  # relative import (for package)
# from .import weather as wd  # relative import (for package)

import math
from datetime import datetime
import numpy as np
'''
문제 -> 동서쪽이 각각 지금 방위각이 반대로 반영되고 있는 것 같음 

'''

# 2. Constants and Conversions
## 2.1. Angle Unit Conversions
d2r = math.pi/180  # Degrees to radians
r2d = 180/math.pi  # Radians to degrees
deg2min = 4        # 1 degree = 4 minutes
hour2deg = 15      # 1 hour = 15 degrees
deg_360 = 360
earth_axial_tilt = 23.45  # Earth's axial tilt [deg]
clear_sky_tolerance = 1.2 # Beam may exceed its clear-sky estimate by this factor [-]

# 3. Solar Position Functions
## 3.1. Equation of Time
def equation_of_time(day_of_year):
    """
    get the difference between true solar time and mean solar time.
    
    Args:
        day_of_year (int): Day of year (1-365)
    
    Returns:
        float: Equation of time in minutes
    """
    B = (day_of_year - 1) * 360/365  # B: angle in degrees

    EOT = 229.2 * (0.000075
               + 0.001868 * np.cos(d2r * B)
               - 0.032077 * np.sin(d2r * B)
               - 0.014615 * np.cos(d2r * 2 * B)
               - 0.04089 * np.sin(d2r * 2 * B)) 
    return EOT

## 3.2. Solar Position Calculator
def get_solar_position(station, SimulationTimeParameters, standard_longitude=135):
    from thermal_network import location as loc
    
    """
    get solar altitude and azimuth for a given location and time.
    
    Args:
        station (str): Observatory name (e.g., 'Gwangju')
        SimulationTimeParameters (object): Time information object
        standard_longitude (float): Standard longitude (default: 135)
    
    Returns:
        tuple: (solar_altitude, solar_azimuth) in degrees
    """
    # Convert time information to numpy arrays
    local_hour = np.array(SimulationTimeParameters.time_range2.hour)
    local_min = np.array(SimulationTimeParameters.time_range2.minute)
    local_sec = np.array(SimulationTimeParameters.time_range2.second)

    # Location information
    local_latitude, local_longitude = loc[station]
    
    # get day of year
    day_of_year = np.array(SimulationTimeParameters.time_range2.dayofyear)
    
    # get equation of time
    EOT = equation_of_time(day_of_year)
    
    # get solar time
    delta_longitude = local_longitude - standard_longitude
    local_time_decimal = local_hour + local_min * c.m2h + local_sec * c.s2h
    solar_time_decimal = local_time_decimal + (delta_longitude * deg2min + EOT) * c.m2h
    
    # get hour angle (-180 to 180 degrees, negative for east, positive for west)
    hour_angle = solar_time_decimal * hour2deg - 180
    
    # get solar declination
    solar_declination = earth_axial_tilt * np.sin(d2r * deg_360 * (284 + day_of_year) / c.y2d)
    
    # get solar altitude
    term_1 = (np.cos(d2r * local_latitude) * np.cos(d2r * solar_declination) * np.cos(d2r * hour_angle)
              + np.sin(d2r * local_latitude) * np.sin(d2r * solar_declination))
    solar_altitude = r2d * np.arcsin(term_1)

    # get solar azimuth (0° at north, clockwise)
    term_2 = (np.sin(d2r * solar_declination) * np.cos(d2r * local_latitude) -
              np.cos(d2r * hour_angle) * np.cos(d2r * solar_declination) * np.sin(d2r * local_latitude)) / np.sin(d2r * (90-solar_altitude))
    
    solar_azimuth = np.where(np.sign(hour_angle) == -1,
                            r2d * np.arccos(term_2),
                            360 - r2d * np.arccos(term_2))

    return solar_altitude, solar_azimuth

# 4. Solar Radiation Functions
## 4.1. Extraterrestrial Radiation
def get_ext_rad(
        weather: wd.WeatherData,
                ):
    """
    get extraterrestrial radiation on a horizontal surface.
    
    Args:
        solar_altitude (float/array): Solar altitude angle in radians
        day_of_year (int/array): Day of year (1-365)
    
    Returns:
        float/array: Extraterrestrial radiation (W/m²)
    """
    sol_alt = weather.sol_alt
    day_of_year = weather.sim_time_params.time_range2.dayofyear

    solar_constant = 1367  # W/m²
    distance_correction = 1 + 0.033 * np.cos(np.radians(360 * day_of_year / 365))
    I_0 = solar_constant * distance_correction * np.sin(sol_alt * c.d2r)
    return np.maximum(0, I_0)

## 4.2. Erbs Model for Diffuse Fraction
def Erbs_diffuse_fraction(
    weather: wd.WeatherData,
        ):
    """
    get diffuse horizontal irradiance using Erbs et al. (1982) model.
    
    Args:
        GHI (array-like): Global Horizontal Irradiance (W/m²)
        solar_altitude (array-like): Solar altitude angle (radians)
        day_of_year (array-like): Day of year (1-365)
    
    Returns:
        tuple: (DHI)
    """
    GHI = weather.GHI
    I0 = get_ext_rad(weather)
    kt = GHI / I0
    
    diffuse_fraction = np.where(
        kt <= 0.22,
        1.0 - 0.09 * kt,
        np.where(
            kt <= 0.80,
            0.9511 - 0.1604 * kt + 4.388 * kt**2 - 16.638 * kt**3 + 12.336 * kt**4,
            0.165
        )
    )
    
    DHI = GHI * diffuse_fraction
    return DHI

## 4.3. Solar Radiation Conversion Functions
def _clear_sky_BHI(
        weather: wd.WeatherData,
        ):
    """
    estimate clear-sky beam irradiance on a horizontal surface.

    Atmospheric transmittance is 0.7**(AM**0.678) (Meinel and Meinel, 1976) with the relative
    air mass AM of Kasten and Young (1989), which stays finite at the horizon.

    Returns:
        array: Clear-sky BHI (W/m²), 0 when the sun is below the horizon
    """
    sol_alt = np.maximum(0, weather.sol_alt)
    air_mass = 1 / (np.sin(c.d2r * sol_alt) + 0.50572 * (sol_alt + 6.07995)**-1.6364)
    return get_ext_rad(weather) * 0.7**(air_mass**0.678)

def get_BHI_DHI(
        weather: wd.WeatherData,
        ):
    """
    Convert Global Horizontal Irradiance to Beam and Diffuse components.

    WeatherData interpolates between hourly means, so close to sunrise and sunset GHI can be too high
    for the solar altitude and BHI / sin(altitude) grows without bound. BHI is therefore limited to
    clear_sky_tolerance times its clear-sky estimate. It can also act with a higher sun, when the air
    is clearer than the estimate assumes or clouds change within the hour. The excess is counted as
    diffuse, so BHI + DHI is always GHI.
    
    Args:
        GHI_MJm2 (float/array): Global Horizontal Irradiance (MJ/m²)
        solar_altitude (float/array): Solar altitude angle
        day_of_year (int/array): Day of year
    
    Returns:
        tuple: (BHI, DHI) in W/m²
    """
    GHI = weather.GHI
    BHI = GHI - Erbs_diffuse_fraction(weather)
    BHI = np.minimum(BHI, clear_sky_tolerance * np.asarray(_clear_sky_BHI(weather)))
    return BHI, GHI - BHI

def get_delta_azi(
        solar_azimuth: np.array,
        surface_azimuth: float,
        ):
    """
    2024-12-21 delta 90도 이상일 때 0되는 부분 제거
    2024-12-14 검토완료 이상 없음
    get the difference between solar and surface azimuth angles.
    
    Args:
        solar_azimuth (float/array): Solar azimuth angle
        surface_azimuth (float): Surface azimuth angle
    
    Returns:
        float/array: Delta azimuth angle
    """
    delta = np.abs(solar_azimuth - surface_azimuth)
    delta = np.where(delta > 180, 360 - delta, delta)
    return delta


def get_Norm_BHI(
        weather,
        construction,
        ):
    """
    get beam radiation on tilted surface.

    cos(입사각) = sin(고도)cos(경사) + cos(고도)sin(경사)cos(방위각 차)
    해가 면의 뒤쪽에 있으면(cos(입사각) < 0) 0이고, 해가 지평선 아래에 있어도 0입니다.
    방위각 차가 90도 이상이어도 해가 높으면 지붕에는 직달일사가 닿습니다.
    
    Args:
        weather: sol_alt, sol_azi (deg), GHI (W/m²), sim_time_params를 가진 기상 데이터
        construction: tilt (deg, 0 = 수평 지붕, 90 = 수직 벽), azimuth (deg, 북쪽 0, 시계방향)를 가진 구조체
    
    Returns:
        array: Beam radiation on tilted surface (W/m²)
    """
    sol_alt = c.d2r * np.asarray(weather.sol_alt, dtype=float)
    sin_alt, cos_alt = np.sin(sol_alt), np.cos(sol_alt)
    BHI, DHI = get_BHI_DHI(weather)
    surface_tilt = c.d2r * construction.tilt
    delta_azimuth = get_delta_azi(weather.sol_azi, construction.azimuth)

    cos_incidence = sin_alt * np.cos(surface_tilt) + cos_alt * np.sin(surface_tilt) * np.cos(c.d2r * delta_azimuth)
    DNI = np.asarray(BHI) / np.where(sin_alt > 0, sin_alt, 1) # 수평 -> 법선면 (해가 지평선 아래면 BHI가 0)
    
    return DNI * np.maximum(0, cos_incidence)


## 4.4. Total Solar Radiation on Tilted Surface
def solar_to_unit_surface(
                        weather,
                        construction,
                        ):
    
    """
    get total solar radiation on a tilted surface.
    
    Args:
        BHI (array-like): Beam Horizontal Irradiance (W/m²)
        DHI (array-like): Diffuse Horizontal Irradiance (W/m²)
        station (str): Observatory name
        SimulationTimeParameters (object): Simulation time information
        surface_tilt (float): Surface tilt angle (degrees)
        surface_azimuth (float): Surface azimuth angle (degrees)
    
    Returns:
        array-like: Total solar radiation on tilted surface (W/m²)
    """

    BHI, DHI = get_BHI_DHI(weather)
    
    surf_tilt = construction.tilt
    VF = (1 + np.cos(c.d2r * surf_tilt))/2

    DHI_surf = np.maximum(0, VF * DHI) # 확산 일사 
    BHI_surf = get_Norm_BHI(weather, construction)
    
    return np.maximum(0, BHI_surf + DHI_surf)