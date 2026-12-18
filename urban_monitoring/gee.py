
"""Google Earth Engine authentication and connection checks."""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Your Google Cloud project ID
DEFAULT_GEE_PROJECT = "curious-skyline-425113-h6"


def authenticate_and_initialize(
    project: Optional[str] = None,
    quiet: bool = False
) -> bool:
    """
    Initialize Google Earth Engine.

    Uses the specified Google Cloud project.
    If authentication is required, it starts the authentication process.

    Returns:
        True if initialization succeeds, otherwise False.
    """

    try:
        import ee
    except ImportError:
        logger.error(
            "earthengine-api is not installed. "
            "Run: pip install earthengine-api"
        )
        return False

    # Use your Google Cloud project
    project = project or DEFAULT_GEE_PROJECT

    kwargs = {"project": project}

    # First attempt: initialize using existing credentials
    try:
        ee.Initialize(**kwargs)

        logger.info(
            "Google Earth Engine initialized successfully "
            "(project: %s)",
            project
        )
        return True

    except Exception as exc:
        logger.info(
            "Earth Engine initialization requires authentication: %s",
            exc
        )

    # Second attempt: authenticate and initialize
    try:
        ee.Authenticate()
        ee.Initialize(**kwargs)

        logger.info(
            "Google Earth Engine authenticated and initialized "
            "(project: %s)",
            project
        )
        return True

    except Exception as exc:
        logger.error(
            "Google Earth Engine authentication failed: %s",
            exc
        )

        logger.error(
            "Check Earth Engine registration, Google Cloud project "
            "permissions, and API activation."
        )

        return False


def verify_connection(
    probe_collection: str = "LANDSAT/LC09/C02/T1_L2"
) -> Optional[int]:
    """
    Verify that Google Earth Engine is accessible.

    Tests the connection using one Landsat 9 image.

    Returns:
        Number of images returned by the test, or None on failure.
    """

    try:
        import ee
    except ImportError:
        logger.error("earthengine-api is not installed.")
        return None

    try:
        # Check Earth Engine connectivity
        count = (
            ee.ImageCollection(probe_collection)
            .limit(1)
            .size()
            .getInfo()
        )

        logger.info(
            "Earth Engine connection verified. "
            "Probe returned %s image(s).",
            count
        )

        return int(count)

    except Exception as exc:
        logger.error(
            "Earth Engine connection check failed: %s",
            exc
        )
        return None


def check_gee_connection(
    project: Optional[str] = None
) -> bool:
    """
    Initialize Earth Engine and verify the connection.
    """

    initialized = authenticate_and_initialize(project=project)

    if not initialized:
        return False

    result = verify_connection()

    return result is not None


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    print("\nChecking Google Earth Engine connection...")

    success = check_gee_connection()

    if success:
        print("\nSUCCESS: Google Earth Engine is connected!")
        print(f"Project: {DEFAULT_GEE_PROJECT}")
    else:
        print("\nFAILED: Google Earth Engine connection failed.")
        print("Check your authentication and Google Cloud settings.")
