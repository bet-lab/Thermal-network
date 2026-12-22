"""Regression coverage for the station table: coordinates must be decimal degrees."""

import unittest

import numpy as np
import pandas as pd

import thermal_network


# Station positions [decimal degrees] published by the Korea Meteorological Administration, read on
# 2026-12-22 from https://data.kma.go.kr/tmeta/stn/selectStnList.do. Where a station has moved, this is
# the published position closest to the table's, which is usually the earlier site.
OFFICIAL = {
    "강릉": (37.7515, 128.8910), "강화": (37.7074, 126.4463), "거제": (34.8882, 128.6046), "거창": (35.6674, 127.9099),
    "고산": (33.2938, 126.1628), "고흥": (34.6183, 127.2757), "광주": (35.1729, 126.8916), "구미": (36.1306, 128.3206),
    "군산": (36.0053, 126.7614), "금산": (36.1056, 127.4818), "남원": (35.4054, 127.3330), "남해": (34.8166, 127.9264),
    "대관령": (37.6771, 128.7183), "대구": (35.8780, 128.6530), "대전": (36.3720, 127.3721), "동두천": (37.9019, 127.0607),
    "동해": (37.5071, 129.1243), "목포": (34.8169, 126.3812), "문경": (36.6273, 128.1488), "밀양": (35.4915, 128.7441),
    "백령도": (37.9661, 124.6305), "보령": (36.3272, 126.5574), "보은": (36.4876, 127.7342), "봉화": (36.9436, 128.9145),
    "부산": (35.1047, 129.0320), "부안": (35.7296, 126.7166), "부여": (36.2724, 126.9208), "산청": (35.4130, 127.8791),
    "서귀포": (33.2462, 126.5653), "서산": (36.7766, 126.4939), "서울": (37.5714, 126.9658), "성산": (33.3868, 126.8802),
    "속초": (38.2509, 128.5647), "수원": (37.2723, 126.9853), "순천": (35.0750, 127.2391), "안동": (36.5729, 128.7073),
    "양평": (37.4886, 127.4945), "여수": (34.7393, 127.7406), "영덕": (36.5334, 129.4093), "영월": (37.1813, 128.4574),
    "영주": (36.8718, 128.5169), "영천": (35.9774, 128.9514), "완도": (34.3959, 126.7018), "울릉도": (37.4813, 130.8986),
    "울산": (35.5601, 129.3203), "울진": (36.9918, 129.4128), "원주": (37.3375, 127.9466), "의성": (36.3561, 128.6886),
    "이천": (37.2640, 127.4842), "인제": (38.0599, 128.1681), "인천": (37.4776, 126.6244), "임실": (35.6120, 127.2856),
    "장수": (35.6570, 127.5203), "장흥": (34.6889, 126.9195), "전주": (35.8215, 127.1550), "정읍": (35.5633, 126.8390),
    "제주": (33.5141, 126.5297), "제천": (37.1593, 128.1943), "진주": (35.1638, 128.0400), "창원": (35.1702, 128.5728),
    "천안": (36.7796, 127.1213), "철원": (38.1479, 127.3042), "청주": (36.6392, 127.4407), "추풍령": (36.2203, 127.9946),
    "춘천": (37.9026, 127.7357), "충주": (36.9705, 127.9525), "태백": (37.1704, 128.9893), "통영": (34.8454, 128.4356),
    "포항": (36.0320, 129.3800), "합천": (35.5651, 128.1699), "해남": (34.5538, 126.5691), "홍천": (37.6836, 127.8804),
    "흑산도": (34.6872, 125.4511),
}


class StationCoordinatesTest(unittest.TestCase):
    """The table must put every station, and so the sun, where it is."""

    def test_every_station_is_at_its_official_position(self) -> None:
        """The table holds whole minutes, so each value is within about one minute of the official one.

        Daegu is the exception, 2.2 minutes from its closest published position.
        """
        self.assertEqual(set(thermal_network.location), set(OFFICIAL))
        for name, official in OFFICIAL.items():
            with self.subTest(station=name):
                miss = 60 * np.abs(np.subtract(thermal_network.location[name], official))
                self.assertLess(miss.max(), 2.3 if name == "대구" else 1.05)

    def test_solar_noon_matches_the_almanac(self) -> None:
        """KMA's surface observation manual (2026.3, section 2.2.2) works out solar noon on 2002-01-01.

        It gives 12:35:27 for Seoul and 12:19:43 for Ulleungdo. The package uses the same equation of
        time for a date in every year. In early January it changes by 28 s per day, and the leap-year
        cycle moves dates by up to a day, so 30 s are allowed. Half a degree of longitude is 120 s.
        """
        grid = thermal_network.SimulationTimeParameters(
            PST=0.0, MST=2.0, dt=1.0, start_time=pd.Timestamp("2002-01-01 11:30")
        )
        for name, noon in (("서울", "12:35:27"), ("울릉도", "12:19:43")):
            with self.subTest(station=name):
                altitude, _ = thermal_network.get_solar_position(name, grid)
                highest = grid.time_range2[int(np.argmax(altitude))]
                late = (highest - pd.Timestamp(f"2002-01-01 {noon}")).total_seconds()
                print(f"{name}: solar noon {highest:%H:%M:%S}, almanac {noon}", flush=True)
                self.assertLess(abs(late), 30)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun != 2 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
