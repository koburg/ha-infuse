"""Regressions reproduced against real Home Assistant Core with a mocked Infuse API."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
import pytest
from homeassistant.const import EVENT_STATE_CHANGED
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.infuse.discovery import ResolvedService
from custom_components.infuse.model import InfuseItem, Playback

BASE = "custom_components.infuse."
API = BASE + "api.InfuseClient.get_now_playing"
SERVICE = "Living Room._infuse-np._tcp.local."
MOVIE = InfuseItem(kind="movie", tmdb_id="1", title="Demo")
IDLE = Playback("idle", None, None, None)


@pytest.fixture(autouse=True)
def no_network():
    """Keep every Bonjour and DNS-SD lookup off the real network."""
    with (
        patch(BASE + "coordinator.InfuseCoordinator.async_start_bonjour_updates", new_callable=AsyncMock),
        patch(BASE + "coordinator.async_resolve_service", new_callable=AsyncMock, return_value=None),
        patch(BASE + "coordinator.async_resolve_unicast", new_callable=AsyncMock, return_value=None),
        patch(BASE + "coordinator.async_discover_unicast_services", new_callable=AsyncMock, return_value=()),
        patch(BASE + "config_flow.async_resolve_unicast", new_callable=AsyncMock, return_value=None),
        patch(BASE + "config_flow.async_resolve_endpoint", new_callable=AsyncMock, return_value=None),
    ):
        yield


def add_entry(hass, *, discovered=False, host="127.0.0.1", port=59900, options=None):
    data = {"host": host, "port": port}
    unique_id = f"manual:{host}:{port}"
    if discovered:
        data["discovery_name"] = SERVICE
        unique_id = f"service:{SERVICE.lower()}"
    entry = MockConfigEntry(
        domain="infuse", title="TV", unique_id=unique_id, data=data, options=options or {},
    )
    entry.add_to_hass(hass)
    return entry


def player(hass):
    return hass.states.async_all("media_player")[0]


async def discover(hass, port, host="127.0.0.1", hostname=None):
    result = await hass.config_entries.flow.async_init(
        "infuse", context={"source": "zeroconf"},
        data=SimpleNamespace(host=host, port=port, name=SERVICE, hostname=hostname),
    )
    await hass.async_block_till_done()
    return result


async def test_single_dropped_request_does_not_flap_player(hass):
    """One lost response must not re-trigger "to: playing" automations."""
    entry = add_entry(hass)
    playing = Playback("playing", 15, 100, MOVIE)
    with patch(API, new_callable=AsyncMock, return_value=playing) as api:
        assert await hass.config_entries.async_setup(entry.entry_id)
        api.side_effect = [aiohttp.ServerDisconnectedError(), playing]
        await hass.data["infuse"][entry.entry_id].async_refresh()
        assert player(hass).state == "playing"


async def test_refused_connection_is_not_retried(hass):
    """A closed port goes straight to Bonjour recovery."""
    entry = add_entry(hass)
    with patch(API, new_callable=AsyncMock, return_value=IDLE) as api:
        assert await hass.config_entries.async_setup(entry.entry_id)
        api.reset_mock()
        api.side_effect = aiohttp.ClientConnectorError(SimpleNamespace(ssl=None, host="h", port=1), OSError(111, "refused"))
        await hass.data["infuse"][entry.entry_id].async_refresh()
        assert api.await_count == 1
        assert player(hass).state == "unavailable"


async def test_recovered_port_is_not_offered_as_a_second_device(hass):
    """The saved port is outdated after recovery; compare the live one too."""
    entry = add_entry(hass)
    with patch(API, new_callable=AsyncMock, return_value=IDLE):
        assert await hass.config_entries.async_setup(entry.entry_id)
        hass.data["infuse"][entry.entry_id].client.update_endpoint("127.0.0.1", 59950)
        result = await discover(hass, 59950)
        assert (result["type"], result["reason"]) == ("abort", "already_configured")

        form = await hass.config_entries.flow.async_init("infuse", context={"source": "user"})
        result = await hass.config_entries.flow.async_configure(
            form["flow_id"], {"host": "127.0.0.1", "port": 59950, "name": "Copy"},
        )
        assert (result["type"], result["reason"]) == ("abort", "already_configured")


async def test_port_change_does_not_reload_or_lose_start_event(hass):
    """tvOS gives Infuse a new port on resume; entities must stay available."""
    entry = add_entry(hass, discovered=True)
    started, states = [], []
    hass.bus.async_listen("infuse_playback_started", started.append)
    with patch(API, new_callable=AsyncMock, return_value=IDLE) as api:
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        coordinator = hass.data["infuse"][entry.entry_id]
        hass.bus.async_listen(
            EVENT_STATE_CHANGED, lambda event: states.append(event.data["new_state"].state),
        )
        api.return_value = Playback("playing", 1, 100, MOVIE)
        await discover(hass, 59901)
        assert entry.data["port"] == 59901
        assert hass.data["infuse"][entry.entry_id] is coordinator
        assert coordinator.client.endpoint == ("127.0.0.1", 59901)
        assert len(started) == 1
        assert "unavailable" not in states


async def test_stale_announcement_keeps_working_endpoint(hass):
    entry = add_entry(hass, discovered=True)

    async def only_current_port(client):
        if client.endpoint[1] != 59900:
            raise aiohttp.ClientConnectionError
        return IDLE

    with patch(API, only_current_port):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await discover(hass, 59901)
        assert hass.data["infuse"][entry.entry_id].client.endpoint == ("127.0.0.1", 59900)
        assert player(hass).state == "idle"


async def test_offline_device_follows_new_address_from_entry(hass):
    entry = add_entry(hass, discovered=True)
    hass.config_entries.async_update_entry(entry, data={**entry.data, "service_hostname": "tv.local"})
    with patch(API, new_callable=AsyncMock, side_effect=aiohttp.ClientConnectionError):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await discover(hass, 59901, host="127.0.0.2", hostname="tv.local.")
        assert hass.data["infuse"][entry.entry_id].client.endpoint == ("127.0.0.2", 59901)


async def test_option_and_title_changes_still_reload(hass):
    entry = add_entry(hass)
    with patch(API, new_callable=AsyncMock, return_value=IDLE):
        assert await hass.config_entries.async_setup(entry.entry_id)
        first = hass.data["infuse"][entry.entry_id]
        hass.config_entries.async_update_entry(entry, options={"poll_interval": 30})
        await hass.async_block_till_done()
        second = hass.data["infuse"][entry.entry_id]
        assert second is not first
        assert second.update_interval.total_seconds() == 30
        hass.config_entries.async_update_entry(entry, title="Renamed")
        await hass.async_block_till_done()
        assert hass.data["infuse"][entry.entry_id] is not second


async def test_offline_device_does_not_delay_startup_with_recovery(hass):
    """Recovery can take ~15 s per sleeping device; run it after setup."""
    entry = add_entry(hass, discovered=True)
    release = asyncio.Event()

    async def slow_lookup(*_args, **_kwargs):
        await release.wait()
        return ResolvedService(("127.0.0.1", 59901), None)

    async def only_new_port(client):
        if client.endpoint[1] != 59901:
            raise aiohttp.ClientConnectionError
        return IDLE

    with (
        patch(API, only_new_port),
        patch(BASE + "coordinator.async_resolve_service", side_effect=slow_lookup) as lookup,
    ):
        assert await asyncio.wait_for(hass.config_entries.async_setup(entry.entry_id), 2)
        assert player(hass).state == "unavailable"
        release.set()
        await hass.async_block_till_done(wait_background_tasks=True)
        assert player(hass).state == "idle"
        assert lookup.await_count == 1


async def test_unloading_during_background_recovery_is_clean(hass):
    entry = add_entry(hass, discovered=True)
    with (
        patch(API, new_callable=AsyncMock, side_effect=aiohttp.ClientConnectionError),
        patch(BASE + "coordinator.async_resolve_service", side_effect=lambda *a, **k: asyncio.Event().wait()),
    ):
        assert await asyncio.wait_for(hass.config_entries.async_setup(entry.entry_id), 2)
        assert await hass.config_entries.async_unload(entry.entry_id)
        assert entry.entry_id not in hass.data["infuse"]


async def test_unexpected_setup_error_is_logged(hass, caplog):
    """The dialog says "Check logs", so there must be something to find."""
    from custom_components.infuse.config_flow import InfuseConfigFlow

    flow = InfuseConfigFlow()
    flow.hass = hass
    with patch(API, new_callable=AsyncMock, side_effect=KeyError("boom")):
        assert await flow._test_connection("127.0.0.1", 1) == "unknown"
    assert "KeyError" in caplog.text


async def test_diagnostics_of_disabled_entry(hass):
    from custom_components.infuse.diagnostics import async_get_config_entry_diagnostics

    result = await async_get_config_entry_diagnostics(hass, add_entry(hass))
    assert result["connected"] is False
    assert "127.0.0.1" not in str(result)


async def test_hostname_entry_recovers_and_keeps_its_hostname(hass):
    """Bonjour answers with IPs, but the form also accepts a host name."""
    entry = add_entry(hass, host="appletv.lan")

    async def only_new_port(client):
        if client.endpoint != ("appletv.lan", 59901):
            raise aiohttp.ClientConnectionError
        return IDLE

    with (
        patch(API, only_new_port),
        patch(BASE + "coordinator.async_resolve_host_ip", new_callable=AsyncMock, return_value="192.0.2.5"),
        patch(BASE + "coordinator.async_discover_unicast_services", new_callable=AsyncMock,
              return_value=(SERVICE,)) as names,
        patch(BASE + "coordinator.async_resolve_unicast", new_callable=AsyncMock,
              return_value=("192.0.2.5", 59901)),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done(wait_background_tasks=True)
        names.assert_awaited_once_with("192.0.2.5")
        assert hass.data["infuse"][entry.entry_id].client.endpoint == ("appletv.lan", 59901)
        assert player(hass).state == "idle"


async def test_hostname_and_address_of_one_device_are_duplicates(hass):
    entry = add_entry(hass, host="appletv.lan")

    async def resolve(host):
        return "192.0.2.5" if host == "appletv.lan" else host

    with (
        patch(API, new_callable=AsyncMock, return_value=IDLE),
        patch(BASE + "coordinator.async_resolve_host_ip", side_effect=resolve),
        patch(BASE + "config_flow.async_resolve_host_ip", side_effect=resolve, create=True),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        result = await discover(hass, 59900, host="192.0.2.5")
        assert (result["type"], result.get("reason")) == ("abort", "already_configured")
        # Another device, or another port on this one, can still be added.
        assert (await discover(hass, 59900, host="192.0.2.6"))["type"] == "form"


@pytest.mark.parametrize("newer", ["entry", "recovery"])
async def test_slow_probe_does_not_replace_newer_endpoint(hass, newer):
    entry = add_entry(hass, discovered=True)
    probing, release = asyncio.Event(), asyncio.Event()

    async def api(client):
        if client.endpoint[1] == 59901:
            probing.set()
            await release.wait()
        return IDLE

    with patch(API, api):
        assert await hass.config_entries.async_setup(entry.entry_id)
        coordinator = hass.data["infuse"][entry.entry_id]
        hass.config_entries.async_update_entry(entry, data={**entry.data, "port": 59901})
        await asyncio.wait_for(probing.wait(), 2)
        if newer == "entry":  # Back to the port that is still in use.
            hass.config_entries.async_update_entry(entry, data={**entry.data, "port": 59900})
            expected = 59900
        else:
            coordinator._update_endpoint(("127.0.0.1", 59902))
            expected = 59902
        release.set()
        await hass.async_block_till_done()
        assert coordinator.client.endpoint == ("127.0.0.1", expected)


async def test_recovery_uses_endpoint_found_meanwhile(hass):
    """Recovery must neither undo a newer endpoint nor report it as offline."""
    entry = add_entry(hass, discovered=True)
    online = {59900}

    async def api(client):
        if client.endpoint[1] == 59901:  # A stale but answering candidate.
            hass.data["infuse"][entry.entry_id]._update_endpoint(("127.0.0.1", 59902))
            online.add(59902)
            return IDLE
        if client.endpoint[1] not in online:
            raise aiohttp.ClientConnectionError
        return IDLE

    with (
        patch(API, api),
        patch(BASE + "coordinator.async_resolve_service", new_callable=AsyncMock,
              return_value=ResolvedService(("127.0.0.1", 59901), None)),
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        coordinator = hass.data["infuse"][entry.entry_id]
        online.clear()
        await coordinator.async_refresh()
        assert coordinator.client.endpoint == ("127.0.0.1", 59902)
        assert player(hass).state == "idle"
