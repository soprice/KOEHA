"""Read playback metadata that Edge publishes to Windows Media Controls."""
import asyncio


def edge_media_title() -> str:
    """Return Edge's media title, or leave the window title in use."""
    try:
        return asyncio.run(_edge_media_title())
    except (ImportError, OSError, TimeoutError):
        return ""


async def _edge_media_title() -> str:
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionManager as SessionManager,
    )
    from winrt.windows.media.control import (
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
    )

    async with asyncio.timeout(2):
        manager = await SessionManager.request_async()
        current = manager.get_current_session()
        paused_title = ""
        for session in sorted(manager.get_sessions(), key=lambda session: session != current):
            try:
                if session.source_app_user_model_id.casefold().partition(".")[0] != "msedge":
                    continue
                playback = session.get_playback_info()
                status = playback.playback_status if playback else None
                if status not in (PlaybackStatus.PLAYING, PlaybackStatus.PAUSED):
                    continue
                media = await session.try_get_media_properties_async()
            except OSError:
                # A tab can close while the session manager is returning its metadata.
                continue
            title = media.title.strip() if media else ""
            if title and status == PlaybackStatus.PLAYING:
                return title
            paused_title = paused_title or title
        return paused_title
