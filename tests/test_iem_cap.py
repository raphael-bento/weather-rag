"""Unit tests for the IEM CAP v1.2 archive parser (offline, no network)."""
from __future__ import annotations

from weather_rag.schema import WeatherEvent, parse_iso
from weather_rag.sources.iem_cap import iem_hour_url, iter_cap_alerts, parse_cap_xml, parse_iem_file

SAMPLE_TEST_ALERT = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
    <identifier>urn:oid:2.49.0.1.840.0-KEEPALIVE-28768</identifier>
    <sender>w-nws.webmaster@noaa.gov</sender>
    <sent>2026-12-01T00:03:32-00:00</sent>
    <status>Test</status>
    <msgType>Alert</msgType>
    <info>
        <language>en-US</language>
        <event>Test Message</event>
        <description>Monitoring message only.</description>
    </info>
</alert>"""

SAMPLE_FLASH_FLOOD = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<alert xmlns="urn:oasis:names:tc:emergency:cap:1.2">
    <identifier>urn:oid:2.49.0.1.840.0.abc123.001.1</identifier>
    <sender>w-nws.webmaster@noaa.gov</sender>
    <sent>2026-12-01T18:15:00-06:00</sent>
    <status>Actual</status>
    <msgType>Update</msgType>
    <references>w-nws.webmaster@noaa.gov,urn:oid:2.49.0.1.840.0.abc000.001.1,2026-12-01T17:45:00-06:00</references>
    <info>
        <language>en-US</language>
        <event>Flash Flood Warning</event>
        <urgency>Immediate</urgency>
        <severity>Severe</severity>
        <certainty>Observed</certainty>
        <effective>2026-12-01T18:15:00-06:00</effective>
        <onset>2026-12-01T18:15:00-06:00</onset>
        <expires>2026-12-01T21:15:00-06:00</expires>
        <senderName>NWS Houston/Galveston TX</senderName>
        <headline>Flash Flood Warning issued December 1 at 6:15PM CST until 9:15PM CST by NWS Houston/Galveston TX</headline>
        <description>Heavy rain is causing flash flooding across Harris County.</description>
        <instruction>Turn around, don't drown when encountering flooded roads.</instruction>
        <parameter>
            <valueName>VTEC</valueName>
            <value>/O.CON.KHGX.FF.W.0042.000000T0000Z-261202T0315Z/</value>
        </parameter>
        <parameter>
            <valueName>expiredReferences</valueName>
            <value>w-nws.webmaster@noaa.gov,2.49.0.1.840.0.old999.001.1,2026-12-01T16:00:00-06:00</value>
        </parameter>
        <parameter>
            <valueName>flashFloodDamageThreat</valueName>
            <value>CONSIDERABLE</value>
        </parameter>
        <area>
            <areaDesc>Harris, TX</areaDesc>
            <polygon>29.70,-95.40 29.80,-95.40 29.80,-95.30 29.70,-95.30</polygon>
            <geocode>
                <valueName>UGC</valueName>
                <value>TXC201</value>
            </geocode>
            <geocode>
                <valueName>UGC</valueName>
                <value>TXZ213</value>
            </geocode>
            <geocode>
                <valueName>SAME</valueName>
                <value>048201</value>
            </geocode>
        </area>
    </info>
</alert>"""


def test_iem_hour_url_format():
    assert iem_hour_url("2026-12-01", 5) == (
        "https://mtarchive.geol.iastate.edu/2026/12/01/text/cap/2026120105_cap.txt"
    )


def test_parse_cap_skips_test_messages():
    assert parse_cap_xml(SAMPLE_TEST_ALERT) is None


def test_parse_cap_flash_flood_fields():
    ev = parse_cap_xml(SAMPLE_FLASH_FLOOD)
    assert ev is not None
    assert ev.event_id == "nws:urn:oid:2.49.0.1.840.0.abc123.001.1"
    assert ev.source == "nws_alert"
    assert ev.zones == ["TXC201", "TXZ213"]
    assert ev.lat is not None and abs(ev.lat - 29.75) < 1e-6
    assert ev.lon is not None and abs(ev.lon - (-95.35)) < 1e-6
    assert ev.attrs["message_type"] == "Update"
    assert ev.attrs["references"] == [
        "urn:oid:2.49.0.1.840.0.abc000.001.1",
        "urn:oid:2.49.0.1.840.0.old999.001.1",
    ]
    assert ev.attrs["vtec_key"] == "vtec:KHGX.FF.W.0042"
    assert ev.attrs["severity"] == "Severe"
    assert ev.attrs["flash_flood_damage_threat"] == "CONSIDERABLE"
    assert "Turn around, don't drown" in ev.text
    assert parse_iso(ev.event_time).hour == 0  # 18:15 CST == 00:15 UTC next day
    # Must round-trip cleanly through WeatherEvent JSON serialisation
    assert WeatherEvent.from_json(ev.to_json()) == ev


def test_parse_iem_concatenated_file():
    raw = f"\x01\n885\nXOUS55 KWBC 010003\n{SAMPLE_TEST_ALERT}\n\x03\n\x01\n912\n{SAMPLE_FLASH_FLOOD}\n\x03"
    assert len(list(iter_cap_alerts(raw))) == 2
    events = parse_iem_file(raw)
    assert len(events) == 1
    assert events[0].attrs["event"] == "Flash Flood Warning"
