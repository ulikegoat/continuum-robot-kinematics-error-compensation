# Actual application screenshots

No browser-workstation screenshot is checked in yet. Run the application manually, then capture and inspect the **actual rendered interface** before adding images here. A scientific plot, mockup or generated image is not an application screenshot.

Suggested views and names:

1. Robot workspace, synthetic `[5, 5, 0]`, visible analytical and reference geometry: `robot_explorer.png`.
2. Compensation workspace, local XY detail and non-overlapping 3D scene: `compensation_detail.png`.
3. Measurements workspace, saved physical test row and Light cloud: `physical_measurements.png`.
4. Analysis workspace, physical random-test metrics: `analysis.png`.
5. Full physical workspace cloud with Fit view: `workspace_overview.png`.

Use the viewport **camera** icon to save a WebGL scene PNG. For a full application screenshot, use the top-toolbar camera icon and select the application tab or window in the browser's capture prompt, or use an OS-level screen capture. Check each resulting image for a nonblank canvas, correct model labels, no overlapped panels, and legible data. Do not embed filenames in the main README until the files truly exist. See the [manual checklist](../../docs/application.md#manual-visual-verification).

The older PySide6 dashboard is still available as a fallback. Its `Ctrl+Shift+S` captures an application-only image with the OpenGL framebuffer composited; images from that application should be labelled as desktop UI, not browser UI.
