"""Antarmuka Web Responsif Desktop & Mobile untuk Rapiin / ShoeSense-CAM IoT.

Mengimplementasikan konsep, palet warna, tipografi, dan tata letak dari folder DESAIN
(`shoesense_cam_iot_design_system.md`, `rapiin_desktop/code.html`, `rapiin_mobile/code.html`)
secara 100% self-contained (tanpa fitur upload, pas 1 layar laptop tanpa scroll,
gradasi kanan-kiri seimbang, dan ikon logo terpasang penuh).
"""

from rapiin_logo import RAPIIN_LOGO_DATA_URI

_SVG_ROUTER = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="13" width="20" height="8" rx="2"/><path d="M6 17h.01"/><path d="M10 17h.01"/><path d="M6.5 9.5a8 8 0 0 1 11 0"/><path d="M9.5 12a4 4 0 0 1 5 0"/></svg>'
_SVG_LAPTOP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="12" rx="2"/><line x1="2" y1="20" x2="22" y2="20"/></svg>'
_SVG_PHONE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="7" y="2" width="10" height="20" rx="2"/><line x1="12" y1="18" x2="12.01" y2="18"/></svg>'
_SVG_SEARCH = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>'
_SVG_FOCUS = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="3"/></svg>'
_SVG_CAMERA = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>'
_SVG_PLAY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg>'
_SVG_STOP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>'
_SVG_BULB = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>'
_SVG_VIDEO = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>'
_SVG_SHELF_CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="6" width="15" height="14" rx="2.5"/><line x1="3" y1="11.5" x2="18" y2="11.5"/><line x1="3" y1="16" x2="18" y2="16"/><line x1="7" y1="9" x2="9" y2="9"/><line x1="12" y1="9" x2="14" y2="9"/><line x1="7" y1="13.8" x2="9.5" y2="13.8"/><circle cx="18.5" cy="6.5" r="4" fill="#0A786A" stroke="#FFFFFF" stroke-width="1.5"/><path d="m16.8 6.5 1.1 1.1 2.2-2.2" stroke="#FFFFFF" stroke-width="1.6"/></svg>'


def render_rapiin_page(mode: str = "iot", has_samples: bool = False) -> str:
    """Bangun halaman HTML lengkap sesuai DESAIN Rapiin untuk tampilan desktop dan mobile.

    Args:
        mode: `"iot"` untuk `6-deployment/modul_iot/app_esp32.py` (ESP32-CAM & Kamera Laptop/HP),
              `"deployment"` untuk `6-deployment/app.py` (Kamera Laptop / HP).
        has_samples: `True` jika berkas contoh Rapi/Tidak Rapi lokal tersedia untuk Simulasi.
    """
    is_iot = mode == "iot"
    default_source = "esp32" if is_iot else "laptop"
    page_title = "Rapiin — Klasifikasi Rapi & Tidak Rapi"

    if is_iot:
        tabs_html = f"""
          <div role="tablist" aria-label="Sumber kamera" class="segmented-tabs">
            <button role="tab" id="tab-esp32" type="button" aria-selected="true" aria-controls="panel-esp32"
              onclick="switchSource('esp32')" class="tab-btn active">
              <span class="icon-sm">{_SVG_ROUTER}</span>
              <span>ESP32-CAM</span>
            </button>
            <button role="tab" id="tab-laptop" type="button" aria-selected="false" aria-controls="panel-laptop"
              onclick="switchSource('laptop')" class="tab-btn">
              <span id="tab-laptop-icon" class="icon-sm">{_SVG_LAPTOP}</span>
              <span id="tab-laptop-label">Kamera Laptop</span>
            </button>
          </div>
        """
    else:
        tabs_html = f"""
          <div role="tablist" aria-label="Sumber kamera" class="segmented-tabs single-tab">
            <button role="tab" id="tab-laptop" type="button" aria-selected="true" aria-controls="panel-laptop"
              onclick="switchSource('laptop')" class="tab-btn active">
              <span id="tab-laptop-icon" class="icon-sm">{_SVG_LAPTOP}</span>
              <span id="tab-laptop-label">Kamera Laptop</span>
            </button>
          </div>
        """

    samples_html = ""
    if has_samples:
        samples_html = """
          <div class="quick-controls">
            <span class="label-muted">Simulasi:</span>
            <button type="button" onclick="runSample('rapi')" class="pill-btn pill-rapi">Rapi</button>
            <button type="button" onclick="runSample('tidak-rapi')" class="pill-btn pill-tidak-rapi">Tidak Rapi</button>
          </div>
        """

    footer_second_label = "LED ESP32" if is_iot else "Metode"
    footer_second_default = "Otomatis" if is_iot else "Mirror TTA"
    default_source_text = "192.168.4.1" if is_iot else "Kamera Laptop"

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{page_title}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Geist+Mono:wght@400;500;600&family=Geist:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
  <style>
    :root {{
      --success: #0A786A;
      --on-success: #FFFFFF;
      --success-container: #D2F2EC;
      --on-success-container: #064E45;
      --primary: #0056B3;
      --primary-container: #0066CC;
      --on-primary: #FFFFFF;
      --error: #BA1A1A;
      --error-container: #FFDAD6;
      --on-error-container: #93000A;
      --surface: #F5F8FA;
      --surface-lowest: #FFFFFF;
      --surface-low: #EFF4F8;
      --surface-high: #E1EAF2;
      --on-surface: #161B22;
      --on-surface-variant: #414E57;
      --outline: #6E7B85;
      --outline-variant: #C2D1DC;
      --font-display: 'Space Grotesk', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      --font-body: 'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      --font-mono: 'Geist Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}

    html, body {{
      margin: 0;
      padding: 0;
      min-height: 100%;
      background-color: #DCE9F5;
      color: var(--on-surface);
      font-family: var(--font-body);
      -webkit-font-smoothing: antialiased;
    }}

    .natural-backdrop {{
      min-height: 100vh;
      min-height: 100dvh;
      display: flex;
      flex-direction: column;
      background-color: #DCE9F5;
      background-image:
        radial-gradient(ellipse 52% 68% at 4% 20%, rgba(0, 102, 204, 0.24) 0%, rgba(125, 188, 248, 0.16) 42%, transparent 74%),
        radial-gradient(ellipse 50% 68% at 96% 80%, rgba(10, 120, 106, 0.24) 0%, rgba(134, 219, 203, 0.18) 44%, transparent 75%),
        radial-gradient(ellipse 42% 46% at 92% 14%, rgba(0, 86, 179, 0.12) 0%, transparent 65%),
        radial-gradient(ellipse 42% 46% at 8% 86%, rgba(10, 120, 106, 0.13) 0%, transparent 65%),
        linear-gradient(125deg, #C7DDF2 0%, #E7F1FA 30%, #F7FAFC 50%, #E3F2EE 72%, #C4E3DB 100%);
    }}

    .hidden {{ display: none !important; }}
    .icon-sm {{
      display: inline-flex;
      width: 17px;
      height: 17px;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    .icon-sm svg {{ width: 17px; height: 17px; }}
    .icon-lg {{
      display: inline-flex;
      width: 24px;
      height: 24px;
      align-items: center;
      justify-content: center;
    }}
    .icon-lg svg {{ width: 24px; height: 24px; }}
    .tabular-nums {{ font-variant-numeric: tabular-nums; }}

    /* Top Bar */
    .topbar {{
      border-bottom: 1px solid rgba(194, 209, 220, 0.9);
      background: rgba(255, 255, 255, 0.88);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      flex-shrink: 0;
      z-index: 15;
    }}
    .topbar-inner {{
      max-width: 896px;
      margin: 0 auto;
      padding: 10px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .brand-logo {{
      width: 46px;
      height: 46px;
      background: transparent;
      border: none;
      padding: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }}
    .brand-logo img {{
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }}
    .brand-text {{
      display: flex;
      flex-direction: column;
    }}
    .brand-title {{
      margin: 0;
      font-family: var(--font-display);
      font-size: 22px;
      font-weight: 700;
      line-height: 26px;
      letter-spacing: -0.25px;
      color: var(--on-surface);
    }}
    .brand-sub {{
      font-size: 12px;
      font-weight: 500;
      line-height: 16px;
      letter-spacing: 0.1px;
      color: var(--on-surface-variant);
    }}

    /* Segmented Pill Switcher */
    .segmented-tabs {{
      display: inline-flex;
      align-items: center;
      padding: 4px;
      border-radius: 9999px;
      background: var(--surface-high);
      border: 1px solid var(--outline-variant);
      gap: 4px;
    }}
    .tab-btn {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      padding: 6px 16px;
      border-radius: 9999px;
      border: none;
      background: transparent;
      color: var(--on-surface-variant);
      font-family: var(--font-body);
      font-size: 13.5px;
      font-weight: 600;
      line-height: 20px;
      cursor: pointer;
      transition: background-color 120ms ease-out, color 120ms ease-out;
    }}
    .tab-btn:hover {{ color: var(--on-surface); }}
    .tab-btn.active {{
      background: var(--primary-container);
      color: var(--on-primary);
    }}

    /* Main Stage */
    .main-stage {{
      flex: 1;
      min-height: 0;
      width: 100%;
      max-width: 780px;
      margin: 0 auto;
      padding: 12px 24px 14px;
      display: flex;
      flex-direction: column;
      align-items: stretch;
      gap: 10px;
    }}

    /* Connection / Source Strip */
    .source-strip {{
      width: 100%;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-shrink: 0;
    }}
    .url-group {{
      flex: 1;
      min-width: 220px;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .field-label {{
      font-size: 12px;
      font-weight: 500;
      color: var(--on-surface-variant);
      white-space: nowrap;
      flex-shrink: 0;
    }}
    .text-input, .cam-select {{
      flex: 1;
      min-width: 140px;
      border-radius: 12px;
      background: var(--surface-lowest);
      border: 1px solid var(--outline-variant);
      padding: 7px 12px;
      font-family: var(--font-mono);
      font-size: 13.5px;
      font-weight: 500;
      line-height: 20px;
      color: var(--on-surface);
      outline: none;
      transition: border-color 120ms ease-out, box-shadow 120ms ease-out;
    }}
    .cam-select {{
      font-family: var(--font-body);
      font-size: 13px;
      max-width: 240px;
    }}
    .text-input:focus, .cam-select:focus {{
      border-color: var(--primary);
      box-shadow: 0 0 0 2px rgba(0, 86, 179, 0.16);
    }}

    .laptop-strip-left {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      flex: 1;
    }}
    .live-dot {{
      width: 10px;
      height: 10px;
      border-radius: 9999px;
      background: var(--outline);
      flex-shrink: 0;
      transition: background-color 120ms ease-out, box-shadow 120ms ease-out;
    }}
    .live-dot.streaming {{
      background: var(--success);
      box-shadow: 0 0 0 4px rgba(10, 120, 106, 0.18);
    }}
    .strip-text {{
      font-size: 13.5px;
      line-height: 20px;
      color: var(--on-surface);
    }}
    .mono-badge {{
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 500;
      color: var(--on-surface-variant);
      white-space: nowrap;
    }}

    /* Subtle Inline Notice */
    .feedback-line {{
      flex-shrink: 0;
      font-size: 12px;
      line-height: 16px;
      color: var(--on-surface-variant);
      padding: 6px 12px;
      border-radius: 10px;
      background: rgba(255, 255, 255, 0.85);
      border: 1px solid var(--outline-variant);
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .feedback-line.error {{
      background: var(--error-container);
      color: var(--on-error-container);
      border-color: rgba(186, 26, 26, 0.25);
    }}
    .feedback-line.success {{
      background: var(--success-container);
      color: var(--on-success-container);
      border-color: rgba(10, 120, 106, 0.25);
    }}

    /* Buttons */
    .btn {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 9px 18px;
      border-radius: 12px;
      border: 1px solid transparent;
      font-family: var(--font-body);
      font-size: 13.5px;
      font-weight: 600;
      line-height: 20px;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 120ms ease-out, opacity 120ms ease-out, transform 120ms ease-out;
    }}
    .btn:active:not(:disabled) {{ transform: scale(0.97); }}
    .btn:disabled {{ opacity: 0.52; cursor: not-allowed; }}
    .btn-primary {{
      background: var(--primary-container);
      color: var(--on-primary);
    }}
    .btn-primary:hover:not(:disabled) {{ opacity: 0.92; }}
    .btn-success {{
      background: var(--success);
      color: var(--on-success);
    }}
    .btn-success:hover:not(:disabled) {{ opacity: 0.92; }}
    .btn-stop {{
      background: var(--error-container);
      color: var(--on-error-container);
      border-color: rgba(186, 26, 26, 0.2);
    }}
    .btn-outline {{
      background: var(--surface-lowest);
      color: var(--on-surface);
      border-color: var(--outline-variant);
      padding: 7px 14px;
    }}
    .btn-outline:hover:not(:disabled) {{ background: var(--surface-high); }}

    /* Centered 4:3 Camera Preview (auto-scaled to fit 1 laptop screen without scroll) */
    .stage-center {{
      flex: 1;
      min-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      width: 100%;
    }}
    .preview-with-ornaments {{
      position: relative;
      display: flex;
      align-items: center;
      justify-content: center;
      max-width: 100%;
      max-height: 100%;
    }}
    .side-ornament {{
      position: absolute;
      top: 50%;
      transform: translateY(-50%);
      display: flex;
      flex-direction: column;
      align-items: center;
      pointer-events: none;
      user-select: none;
    }}
    .side-ornament-left {{ right: calc(100% + clamp(36px, 6vw, 112px)); }}
    .side-ornament-right {{ left: calc(100% + clamp(36px, 6vw, 112px)); }}
    .ornament-line-top {{
      width: 1px;
      height: 44px;
      margin-bottom: 14px;
      background: linear-gradient(to bottom, transparent, rgba(110, 123, 133, 0.30));
    }}
    .ornament-line-bottom {{
      width: 1px;
      height: 44px;
      margin-top: 12px;
      background: linear-gradient(to top, transparent, rgba(110, 123, 133, 0.30));
    }}
    .ornament-outer {{
      width: 84px;
      height: 84px;
      border-radius: 9999px;
      background: rgba(255, 255, 255, 0.56);
      border: 1px solid rgba(194, 209, 220, 0.72);
      box-shadow: 0 6px 20px rgba(18, 52, 77, 0.04);
      padding: 9px;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .ornament-inner {{
      width: 100%;
      height: 100%;
      border-radius: 9999px;
      background: rgba(235, 245, 250, 0.78);
      border: 1px dashed rgba(0, 102, 204, 0.22);
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--primary);
    }}
    .ornament-inner svg {{
      width: 26px;
      height: 26px;
    }}
    .ornament-dots {{
      margin-top: 14px;
      display: flex;
      align-items: center;
      gap: 6px;
    }}
    .ornament-dot-green {{
      width: 6px;
      height: 6px;
      border-radius: 9999px;
      background: var(--success);
    }}
    .ornament-dot-blue {{
      width: 6px;
      height: 6px;
      border-radius: 9999px;
      background: var(--primary-container);
    }}
    .ornament-dot-bar {{
      width: 22px;
      height: 1px;
      background: rgba(110, 123, 133, 0.28);
    }}
    @media (max-width: 959px) {{
      .side-ornament {{ display: none; }}
    }}
    .preview-card {{
      width: fit-content;
      max-width: 100%;
      max-height: 100%;
      border-radius: 20px;
      background: rgba(255, 255, 255, 0.96);
      border: 1px solid var(--outline-variant);
      padding: 7px;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 10px 28px rgba(18, 52, 77, 0.06);
    }}
    .viewfinder {{
      position: relative;
      width: min(716px, calc((100dvh - 246px) * 4 / 3));
      max-width: calc(100vw - 64px);
      aspect-ratio: 4 / 3;
      border-radius: 15px;
      background: var(--surface-low);
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .idle-viewfinder {{
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      padding: 20px;
      gap: 8px;
    }}
    .idle-icon-circle {{
      width: 52px;
      height: 52px;
      border-radius: 9999px;
      background: var(--surface-lowest);
      border: 1px solid var(--outline-variant);
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--primary);
    }}
    .idle-title {{
      margin: 0;
      font-size: 15.5px;
      font-weight: 600;
      line-height: 22px;
      color: var(--on-surface);
    }}
    .idle-desc {{
      margin: 0;
      font-size: 12px;
      line-height: 18px;
      color: var(--on-surface-variant);
      max-width: 380px;
    }}
    .media-el {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
    }}

    /* Overlay Pills (Strict DESAIN: No Accuracy Percentage) */
    .overlay-pill {{
      position: absolute;
      top: 12px;
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 14px;
      border-radius: 9999px;
      background: rgba(255, 255, 255, 0.94);
      border: 1px solid var(--outline-variant);
      font-size: 13.5px;
      font-weight: 600;
      line-height: 20px;
      animation: pill-enter 220ms cubic-bezier(0.2, 0, 0, 1);
    }}
    @keyframes pill-enter {{
      from {{ opacity: 0; transform: translateY(-4px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}
    .overlay-verdict {{ left: 12px; }}
    .overlay-led {{
      right: 12px;
      font-size: 12px;
      font-weight: 500;
      padding: 5px 12px;
      color: var(--on-surface-variant);
    }}
    .verdict-dot {{
      width: 10px;
      height: 10px;
      border-radius: 9999px;
      flex-shrink: 0;
    }}
    .verdict-dot.rapi {{ background: var(--success); }}
    .verdict-dot.tidak-rapi {{ background: var(--error); }}
    .text-rapi {{ color: var(--success); }}
    .text-tidak-rapi {{ color: var(--error); }}
    .text-muted {{ color: var(--on-surface-variant); }}

    /* Action Row */
    .actions-row {{
      width: 100%;
      flex-shrink: 0;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }}
    .primary-actions {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }}
    .quick-controls {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .label-muted {{
      font-size: 12px;
      font-weight: 500;
      color: var(--on-surface-variant);
    }}
    .pill-btn {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 6px 12px;
      border-radius: 9999px;
      border: 1px solid transparent;
      font-family: var(--font-body);
      font-size: 12px;
      font-weight: 500;
      line-height: 16px;
      cursor: pointer;
      transition: opacity 120ms ease-out;
    }}
    .pill-btn:hover {{ opacity: 0.88; }}
    .pill-rapi {{ background: var(--success-container); color: var(--on-success-container); }}
    .pill-tidak-rapi {{ background: var(--error-container); color: var(--on-error-container); }}

    /* Footer Info Line */
    .info-footer {{
      width: 100%;
      flex-shrink: 0;
      padding-top: 8px;
      border-top: 1px solid rgba(194, 209, 220, 0.95);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .info-footer-left {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 14px;
    }}
    .info-pair {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .info-key {{
      font-size: 12px;
      font-weight: 500;
      color: var(--on-surface-variant);
    }}
    .info-val {{
      font-size: 13.5px;
      font-weight: 600;
      color: var(--on-surface);
    }}
    .info-val-mono {{
      font-family: var(--font-mono);
      font-size: 12px;
      font-weight: 500;
      color: var(--on-surface);
      max-width: 240px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .sep-dot {{ color: var(--outline); }}

    /* Sticky Bottom Action Dock (Mobile Only) */
    .mobile-dock {{
      display: none;
      position: fixed;
      bottom: 0;
      left: 0;
      right: 0;
      z-index: 20;
      background: rgba(239, 244, 248, 0.96);
      backdrop-filter: blur(8px);
      -webkit-backdrop-filter: blur(8px);
      border-top: 1px solid var(--outline-variant);
      padding: 12px 16px calc(12px + env(safe-area-inset-bottom, 0px));
    }}
    .mobile-dock-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }}

    /* Laptop / Desktop: 1 layar penuh tanpa geser-geser */
    @media (min-width: 640px) and (min-height: 580px) {{
      .natural-backdrop {{
        height: 100dvh;
        overflow: hidden;
      }}
    }}

    /* Jika jendela browser desktop diperpendek drastis */
    @media (min-width: 640px) and (max-height: 579px) {{
      .viewfinder {{
        width: 460px;
        max-width: 100%;
      }}
    }}

    /* Responsive Swap */
    .only-mobile {{ display: none; }}
    .only-desktop {{ display: inline; }}

    @media (max-width: 639px) {{
      .only-mobile {{ display: inline; }}
      .only-desktop {{ display: none; }}
      .natural-backdrop {{
        padding-bottom: 84px;
        background-image:
          radial-gradient(circle at 10% 15%, rgba(0, 102, 204, 0.16) 0%, transparent 52%),
          radial-gradient(circle at 90% 80%, rgba(10, 120, 106, 0.18) 0%, transparent 55%),
          linear-gradient(155deg, #D3E4F4 0%, #F5F8FA 48%, #CBE5DE 100%);
      }}
      .topbar {{ position: sticky; top: 0; }}
      .topbar-inner {{
        padding: 12px 16px;
        gap: 10px;
      }}
      .brand-logo {{ width: 42px; height: 42px; padding: 0; }}
      .brand-title {{ font-size: 20px; line-height: 24px; letter-spacing: -0.2px; }}
      .segmented-tabs {{
        width: 100%;
        display: grid;
        grid-template-columns: 1fr 1fr;
      }}
      .segmented-tabs.single-tab {{ grid-template-columns: 1fr; }}
      .tab-btn {{
        padding: 7px 10px;
        font-size: 12px;
      }}
      .main-stage {{
        padding: 14px 16px;
        gap: 12px;
      }}
      .stage-center {{ display: block; }}
      .preview-card {{
        width: 100%;
        padding: 6px;
      }}
      .viewfinder {{
        width: 100%;
        max-width: 100%;
        aspect-ratio: 4 / 3;
      }}
      .idle-icon-circle {{ width: 46px; height: 46px; }}
      .idle-title {{ font-size: 14px; }}
      .overlay-pill {{
        top: 10px;
        padding: 4px 10px;
        font-size: 12px;
      }}
      .overlay-verdict {{ left: 10px; }}
      .overlay-led {{ right: 10px; }}
      .cam-select {{ max-width: 100%; width: 100%; }}
      .primary-actions {{ display: none; }}
      .quick-controls {{
        width: 100%;
        justify-content: space-between;
      }}
      .info-footer {{
        flex-direction: column;
        align-items: stretch;
        gap: 6px;
      }}
      .info-footer-left {{
        flex-direction: column;
        align-items: stretch;
        gap: 6px;
      }}
      .sep-dot {{ display: none; }}
      .info-pair {{
        display: flex;
        justify-content: space-between;
        width: 100%;
      }}
      .mobile-dock {{ display: block; }}
      .mobile-dock .btn {{
        width: 100%;
        padding: 10px 12px;
        font-size: 13px;
      }}
    }}
  </style>
</head>
<body>
  <div class="natural-backdrop">
    <!-- Minimal Top Bar -->
    <header class="topbar">
      <div class="topbar-inner">
        <div class="brand">
          <div class="brand-logo">
            <img src="{RAPIIN_LOGO_DATA_URI}" alt="Logo Rapiin">
          </div>
          <div class="brand-text">
            <h1 class="brand-title">Rapiin</h1>
            <span class="brand-sub">Klasifikasi Rapi &amp; Tidak Rapi</span>
          </div>
        </div>
        {tabs_html}
      </div>
    </header>

    <!-- Centered Main Stage -->
    <main class="main-stage">
      <!-- Panel: ESP32-CAM (IoT Mode) -->
      <div id="panel-esp32" role="tabpanel" aria-labelledby="tab-esp32" class="source-strip {'hidden' if not is_iot else ''}">
        <div class="url-group">
          <label for="esp32-url-input" class="field-label only-desktop">ESP32 URL</label>
          <input id="esp32-url-input" type="url" value="http://192.168.4.1" placeholder="http://192.168.4.1"
            oninput="updateSourceInfo()" class="text-input tabular-nums" aria-label="ESP32 URL">
        </div>
        <button id="btn-cari-otomatis" type="button" onclick="scanEsp32()" class="btn btn-outline">
          <span class="icon-sm">{_SVG_SEARCH}</span>
          <span id="btn-cari-label" class="only-desktop">Cari Otomatis</span>
          <span id="m-cari-label" class="only-mobile">Cari</span>
        </button>
      </div>

      <!-- Panel: Kamera Laptop -->
      <div id="panel-laptop" role="tabpanel" aria-labelledby="tab-laptop" class="source-strip {'hidden' if is_iot else ''}">
        <div class="laptop-strip-left">
          <span id="laptop-dot" class="live-dot"></span>
          <span id="laptop-status-text" class="strip-text">Kamera siap digunakan</span>
          <select id="laptop-cam-select" aria-label="Pilih Perangkat Kamera" class="cam-select hidden">
            <option value="">Kamera Default</option>
          </select>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <button id="btn-toggle-laptop" type="button" onclick="toggleLaptopCamera()" class="btn btn-outline">
            <span class="icon-sm">{_SVG_VIDEO}</span>
            <span id="btn-toggle-laptop-label">Nyalakan Kamera</span>
          </button>
          <span class="mono-badge only-desktop tabular-nums">640 × 480 px</span>
        </div>
      </div>

      <!-- Inline Feedback Notice (hidden until needed) -->
      <div id="feedback-line" class="feedback-line hidden" role="status" aria-live="polite"></div>

      <!-- Centered 4:3 Camera Preview Stage -->
      <div class="stage-center">
        <div class="preview-with-ornaments">
          <!-- Hiasan Kiri Preview Kamera -->
          <div class="side-ornament side-ornament-left" aria-hidden="true">
            <span class="ornament-line-top"></span>
            <div class="ornament-outer">
              <div class="ornament-inner">
                {_SVG_SHELF_CHECK}
              </div>
            </div>
            <div class="ornament-dots">
              <span class="ornament-dot-green"></span>
              <span class="ornament-dot-bar"></span>
              <span class="ornament-dot-blue"></span>
            </div>
            <span class="ornament-line-bottom"></span>
          </div>

          <section class="preview-card">
            <div id="viewfinder" class="viewfinder">
              <div id="idle-viewfinder" class="idle-viewfinder">
                <div class="idle-icon-circle">
                  <span class="icon-lg">{_SVG_FOCUS}</span>
                </div>
                <p class="idle-title">Preview Kamera 640 × 480 px</p>
                <p class="idle-desc">Arahkan kamera ke rak sepatu, lalu klik Ambil Foto &amp; Prediksi.</p>
              </div>

              <video id="laptop-video" autoplay playsinline muted class="media-el hidden"></video>
              <img id="preview-image" alt="Hasil tangkapan kamera rak sepatu" class="media-el hidden">

              <!-- Binary Classification Pill (Strictly without accuracy percentage) -->
              <div id="overlay-verdict" class="overlay-pill overlay-verdict hidden">
                <span id="overlay-dot" class="verdict-dot rapi"></span>
                <span id="overlay-text" class="text-rapi">Rapi</span>
              </div>

              <!-- Hardware / Mode Pill -->
              <div id="overlay-led" class="overlay-pill overlay-led hidden">
                <span id="overlay-led-icon" class="icon-sm">{_SVG_BULB}</span>
                <span id="overlay-led-text">LED Mati</span>
              </div>
            </div>
          </section>

          <!-- Hiasan Kanan Preview Kamera -->
          <div class="side-ornament side-ornament-right" aria-hidden="true">
            <span class="ornament-line-top"></span>
            <div class="ornament-outer">
              <div class="ornament-inner">
                {_SVG_CAMERA}
              </div>
            </div>
            <div class="ornament-dots">
              <span class="ornament-dot-blue"></span>
              <span class="ornament-dot-bar"></span>
              <span class="ornament-dot-green"></span>
            </div>
            <span class="ornament-line-bottom"></span>
          </div>
        </div>
      </div>

      <!-- Action Buttons (Desktop) & Simulasi -->
      <div class="actions-row">
        <div class="primary-actions">
          <button id="btn-capture" type="button" onclick="captureAndPredict()" class="btn btn-primary">
            <span class="icon-sm">{_SVG_CAMERA}</span>
            <span id="btn-capture-label">Ambil Foto &amp; Prediksi</span>
          </button>

          <button id="btn-monitor" type="button" onclick="toggleMonitoring()" class="btn btn-success">
            <span id="btn-monitor-icon" class="icon-sm">{_SVG_PLAY}</span>
            <span id="btn-monitor-label" class="tabular-nums">Pantau 5 dtk</span>
          </button>
        </div>

        {samples_html}
      </div>

      <!-- Essential Info Footer Line (No Extra Boxes) -->
      <footer class="info-footer">
        <div class="info-footer-left">
          <div class="info-pair">
            <span class="info-key only-desktop">Status:</span>
            <span class="info-key only-mobile">Status Klasifikasi</span>
            <span id="info-status" class="info-val">Menunggu Foto</span>
          </div>
          <span class="sep-dot" aria-hidden="true">·</span>
          <div class="info-pair">
            <span class="info-key only-desktop">{footer_second_label}:</span>
            <span class="info-key only-mobile">{footer_second_label}</span>
            <span id="info-led" class="info-val">{footer_second_default}</span>
          </div>
        </div>
        <div class="info-pair">
          <span class="info-key only-desktop">Sumber:</span>
          <span class="info-key only-mobile">Sumber</span>
          <span id="info-source" class="info-val-mono tabular-nums">{default_source_text}</span>
        </div>
      </footer>
    </main>

    <!-- Sticky Bottom Action Dock (Mobile Only) -->
    <nav aria-label="Aksi utama kamera" class="mobile-dock">
      <div class="mobile-dock-grid">
        <button id="m-btn-capture" type="button" onclick="captureAndPredict()" class="btn btn-primary">
          <span class="icon-sm">{_SVG_CAMERA}</span>
          <span id="m-capture-label">Ambil Foto</span>
        </button>

        <button id="m-btn-monitor" type="button" onclick="toggleMonitoring()" class="btn btn-success">
          <span id="m-mon-icon" class="icon-sm">{_SVG_PLAY}</span>
          <span id="m-mon-label" class="tabular-nums">Pantau 5 dtk</span>
        </button>
      </div>
    </nav>
  </div>

  <script>
    const APP_MODE = "{mode}";
    let currentSource = "{default_source}";
    let monitorTimer = null;
    let countdownTimer = null;
    let countdown = 5;
    let isMonitoring = false;
    let isBusy = false;
    let laptopStream = null;

    const SVG_PLAY = `{_SVG_PLAY}`;
    const SVG_STOP = `{_SVG_STOP}`;
    const SVG_LAPTOP = `{_SVG_LAPTOP}`;
    const SVG_PHONE = `{_SVG_PHONE}`;

    function isMobileViewportOrDevice() {{
      return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '')
        || window.matchMedia('(max-width: 639px)').matches;
    }}

    function getLocalCameraLabel() {{
      return isMobileViewportOrDevice() ? 'Kamera HP' : 'Kamera Laptop';
    }}

    function applyDeviceCameraLabels() {{
      const isMob = isMobileViewportOrDevice();
      const camLabel = getLocalCameraLabel();
      const tabIcon = document.getElementById('tab-laptop-icon');
      const tabText = document.getElementById('tab-laptop-label');
      if (tabIcon) tabIcon.innerHTML = isMob ? SVG_PHONE : SVG_LAPTOP;
      if (tabText) tabText.textContent = camLabel;

      const statusText = document.getElementById('laptop-status-text');
      if (statusText) {{
        statusText.textContent = laptopStream ? `${{camLabel}} aktif` : `${{camLabel}} siap digunakan`;
      }}

      const sel = document.getElementById('laptop-cam-select');
      if (sel && sel.options.length === 1 && !sel.options[0].value) {{
        sel.options[0].textContent = `${{camLabel}} Default`;
      }}
      if (currentSource === 'laptop') {{
        updateSourceInfo();
      }}
    }}

    function checkCameraSecurityContext() {{
      if (window.isSecureContext) return true;
      const camLabel = getLocalCameraLabel();
      showFeedback(
        `Akses ${{camLabel}} diblokir browser pada koneksi HTTP (${{location.origin}}). Jalankan server dengan opsi --https lalu buka https://${{location.host}}/`,
        'error'
      );
      return false;
    }}

    function showFeedback(message, tone = 'neutral') {{
      const box = document.getElementById('feedback-line');
      if (!message) {{
        box.classList.add('hidden');
        box.textContent = '';
        return;
      }}
      box.className = 'feedback-line' + (tone === 'error' ? ' error' : tone === 'success' ? ' success' : '');
      box.textContent = message;
    }}

    function resetStageToIdle() {{
      document.getElementById('laptop-video').classList.add('hidden');
      const img = document.getElementById('preview-image');
      img.removeAttribute('src');
      img.classList.add('hidden');
      document.getElementById('idle-viewfinder').classList.remove('hidden');
      document.getElementById('overlay-verdict').classList.add('hidden');
      document.getElementById('overlay-led').classList.add('hidden');

      const infoStatus = document.getElementById('info-status');
      infoStatus.textContent = 'Menunggu Foto';
      infoStatus.className = 'info-val';

      const infoLed = document.getElementById('info-led');
      infoLed.textContent = APP_MODE === 'iot' ? 'Otomatis' : 'Mirror TTA';
      infoLed.className = 'info-val';
    }}

    function stopMonitoring() {{
      isMonitoring = false;
      if (monitorTimer) {{ clearTimeout(monitorTimer); monitorTimer = null; }}
      if (countdownTimer) {{ clearInterval(countdownTimer); countdownTimer = null; }}

      const btn = document.getElementById('btn-monitor');
      const icon = document.getElementById('btn-monitor-icon');
      const label = document.getElementById('btn-monitor-label');
      const mBtn = document.getElementById('m-btn-monitor');
      const mIcon = document.getElementById('m-mon-icon');
      const mLabel = document.getElementById('m-mon-label');

      btn.className = 'btn btn-success';
      icon.innerHTML = SVG_PLAY;
      label.textContent = 'Pantau 5 dtk';
      mBtn.className = 'btn btn-success';
      mIcon.innerHTML = SVG_PLAY;
      mLabel.textContent = 'Pantau 5 dtk';
    }}

    function stopLaptopCamera() {{
      stopMonitoring();
      if (laptopStream) {{
        laptopStream.getTracks().forEach(t => t.stop());
        laptopStream = null;
      }}
      const vid = document.getElementById('laptop-video');
      vid.srcObject = null;
      vid.classList.add('hidden');
      document.getElementById('laptop-dot').className = 'live-dot';
      document.getElementById('laptop-status-text').textContent = `${{getLocalCameraLabel()}} siap digunakan`;
      document.getElementById('btn-toggle-laptop-label').textContent = 'Nyalakan Kamera';
      document.getElementById('laptop-cam-select').classList.add('hidden');
    }}

    async function refreshLaptopDevices() {{
      if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
      try {{
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cams = devices.filter(d => d.kind === 'videoinput');
        const sel = document.getElementById('laptop-cam-select');
        const prev = sel.value;
        sel.innerHTML = '';
        if (cams.length <= 1) {{
          sel.classList.add('hidden');
          const opt = document.createElement('option');
          opt.value = cams[0]?.deviceId || '';
          opt.textContent = cams[0]?.label || `${{getLocalCameraLabel()}} Default`;
          sel.appendChild(opt);
          return;
        }}
        sel.classList.remove('hidden');
        cams.forEach((cam, idx) => {{
          const opt = document.createElement('option');
          opt.value = cam.deviceId;
          opt.textContent = cam.label || `${{getLocalCameraLabel()}} #${{idx + 1}}`;
          sel.appendChild(opt);
        }});
        if (prev && cams.some(c => c.deviceId === prev)) sel.value = prev;
      }} catch (_) {{}}
    }}

    async function startLaptopCamera() {{
      stopLaptopCamera();
      if (!checkCameraSecurityContext()) return false;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {{
        showFeedback(`Browser tidak mendukung akses ${{getLocalCameraLabel()}} pada perangkat ini.`, 'error');
        return false;
      }}
      const sel = document.getElementById('laptop-cam-select');
      const deviceId = sel.value;
      const attempts = deviceId
        ? [
            {{ video: {{ deviceId: {{ exact: deviceId }}, width: {{ ideal: 640 }}, height: {{ ideal: 480 }} }}, audio: false }},
            {{ video: {{ deviceId: {{ exact: deviceId }} }}, audio: false }},
          ]
        : [
            {{ video: {{ facingMode: {{ ideal: 'environment' }}, width: {{ ideal: 640 }}, height: {{ ideal: 480 }} }}, audio: false }},
            {{ video: {{ facingMode: 'environment' }}, audio: false }},
            {{ video: true, audio: false }},
          ];

      let stream = null;
      let lastErr = null;
      for (const constraints of attempts) {{
        try {{
          stream = await navigator.mediaDevices.getUserMedia(constraints);
          break;
        }} catch (err) {{
          lastErr = err;
          if (err && (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')) {{
            break;
          }}
        }}
      }}

      if (!stream) {{
        const msg = lastErr ? lastErr.message : 'Kamera tidak tersedia';
        showFeedback(`Gagal menyalakan ${{getLocalCameraLabel()}}: ${{msg}}`, 'error');
        return false;
      }}

      laptopStream = stream;
      const vid = document.getElementById('laptop-video');
      vid.srcObject = laptopStream;
      document.getElementById('idle-viewfinder').classList.add('hidden');
      document.getElementById('preview-image').classList.add('hidden');
      vid.classList.remove('hidden');
      document.getElementById('laptop-dot').className = 'live-dot streaming';
      document.getElementById('laptop-status-text').textContent = `${{getLocalCameraLabel()}} aktif`;
      document.getElementById('btn-toggle-laptop-label').textContent = 'Matikan Kamera';
      await refreshLaptopDevices();
      updateSourceInfo();
      showFeedback('');
      return true;
    }}

    function toggleLaptopCamera() {{
      if (laptopStream) {{
        stopLaptopCamera();
        resetStageToIdle();
      }} else {{
        startLaptopCamera();
      }}
    }}

    function switchSource(source) {{
      currentSource = source;
      showFeedback('');

      const tabEsp = document.getElementById('tab-esp32');
      const tabLaptop = document.getElementById('tab-laptop');
      const panelEsp = document.getElementById('panel-esp32');
      const panelLaptop = document.getElementById('panel-laptop');

      [tabEsp, tabLaptop].forEach(t => {{
        if (!t) return;
        t.setAttribute('aria-selected', 'false');
        t.classList.remove('active');
      }});
      [panelEsp, panelLaptop].forEach(p => {{
        if (p) p.classList.add('hidden');
      }});

      if (source === 'esp32') {{
        stopLaptopCamera();
        resetStageToIdle();
        if (tabEsp) {{ tabEsp.setAttribute('aria-selected', 'true'); tabEsp.classList.add('active'); }}
        if (panelEsp) panelEsp.classList.remove('hidden');
      }} else {{
        stopMonitoring();
        resetStageToIdle();
        if (tabLaptop) {{ tabLaptop.setAttribute('aria-selected', 'true'); tabLaptop.classList.add('active'); }}
        if (panelLaptop) panelLaptop.classList.remove('hidden');
        refreshLaptopDevices();
        checkCameraSecurityContext();
      }}
      updateSourceInfo();
    }}

    function updateSourceInfo() {{
      const el = document.getElementById('info-source');
      if (currentSource === 'esp32') {{
        const val = document.getElementById('esp32-url-input').value.replace(/^https?:\\/\\//, '');
        el.textContent = val || '192.168.4.1';
      }} else {{
        const sel = document.getElementById('laptop-cam-select');
        el.textContent = (sel && sel.options[sel.selectedIndex]?.text) || getLocalCameraLabel();
      }}
    }}

    function applyClassificationView(data, options = {{}}) {{
      const isRapi = Number(data.label) === 1;
      const idle = document.getElementById('idle-viewfinder');
      const img = document.getElementById('preview-image');
      const vid = document.getElementById('laptop-video');
      const verdictBox = document.getElementById('overlay-verdict');
      const verdictDot = document.getElementById('overlay-dot');
      const verdictText = document.getElementById('overlay-text');
      const ledBox = document.getElementById('overlay-led');
      const ledIcon = document.getElementById('overlay-led-icon');
      const ledText = document.getElementById('overlay-led-text');
      const infoStatus = document.getElementById('info-status');
      const infoLed = document.getElementById('info-led');

      idle.classList.add('hidden');
      if (options.keepVideoVisible) {{
        vid.classList.remove('hidden');
        img.classList.add('hidden');
      }} else {{
        vid.classList.add('hidden');
        if (data.image_data_uri) img.src = data.image_data_uri;
        img.classList.remove('hidden');
      }}

      verdictBox.classList.remove('hidden');
      ledBox.classList.remove('hidden');

      if (isRapi) {{
        verdictDot.className = 'verdict-dot rapi';
        verdictText.textContent = 'Rapi';
        verdictText.className = 'text-rapi';
        infoStatus.textContent = 'Rapi';
        infoStatus.className = 'info-val text-rapi';
      }} else {{
        verdictDot.className = 'verdict-dot tidak-rapi';
        verdictText.textContent = 'Tidak Rapi';
        verdictText.className = 'text-tidak-rapi';
        infoStatus.textContent = 'Tidak Rapi';
        infoStatus.className = 'info-val text-tidak-rapi';
      }}

      if (options.sourceMode === 'esp32') {{
        const led = data.led_action || {{}};
        const ledOn = led.ok ? led.led_state === 'on' : !isRapi;
        if (ledOn) {{
          ledIcon.className = 'icon-sm text-tidak-rapi';
          ledText.textContent = led.ok === false && led.error ? 'LED Gagal' : 'LED Menyala';
          ledText.className = 'text-tidak-rapi';
          infoLed.textContent = led.ok === false && led.error ? 'Gagal' : 'Menyala';
          infoLed.className = 'info-val text-tidak-rapi';
        }} else {{
          ledIcon.className = 'icon-sm text-muted';
          ledText.textContent = 'LED Mati';
          ledText.className = 'text-muted';
          infoLed.textContent = 'Mati';
          infoLed.className = 'info-val';
        }}
      }} else if (APP_MODE === 'iot') {{
        ledIcon.className = 'icon-sm text-muted';
        ledText.textContent = options.badgeLabel || 'Non-ESP32';
        ledText.className = 'text-muted';
        infoLed.textContent = 'Nonaktif';
        infoLed.className = 'info-val text-muted';
      }} else {{
        ledIcon.className = 'icon-sm text-muted';
        ledText.textContent = 'Mirror TTA';
        ledText.className = 'text-muted';
        infoLed.textContent = 'Mirror TTA';
        infoLed.className = 'info-val';
      }}
    }}

    async function scanEsp32() {{
      const dLabel = document.getElementById('btn-cari-label');
      const mLabel = document.getElementById('m-cari-label');
      dLabel.textContent = 'Memindai...';
      mLabel.textContent = '...';
      showFeedback('Mencari perangkat ESP32-CAM lewat UDP port 4210 & HTTP...');
      try {{
        const res = await fetch('/api/v1/esp32/discover', {{ method: 'POST' }});
        const data = await res.json();
        if (data.found) {{
          document.getElementById('esp32-url-input').value = data.esp32_url;
          updateSourceInfo();
          dLabel.textContent = 'Terhubung';
          mLabel.textContent = 'OK';
          showFeedback('ESP32-CAM ditemukan pada ' + data.esp32_url, 'success');
        }} else {{
          dLabel.textContent = 'Tidak Ditemukan';
          mLabel.textContent = 'Gagal';
          showFeedback(data.message || 'ESP32-CAM belum merespons.', 'error');
        }}
      }} catch (err) {{
        dLabel.textContent = 'Gagal';
        mLabel.textContent = 'Gagal';
        showFeedback('Gagal memindai ESP32-CAM: ' + err.message, 'error');
      }} finally {{
        setTimeout(() => {{
          dLabel.textContent = 'Cari Otomatis';
          mLabel.textContent = 'Cari';
        }}, 1600);
      }}
    }}

    async function predictEsp32Once() {{
      const url = document.getElementById('esp32-url-input').value.trim() || 'http://192.168.4.1';
      const res = await fetch('/api/v1/esp32/capture-predict', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ esp32_url: url, auto_led: true }})
      }});
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Gagal mengambil foto dari ESP32-CAM');
      applyClassificationView(data, {{ sourceMode: 'esp32' }});
      document.getElementById('info-source').textContent = (data.esp32_url || url).replace(/^https?:\\/\\//, '');
      showFeedback('');
    }}

    async function predictLaptopOnce() {{
      if (!laptopStream) {{
        const ok = await startLaptopCamera();
        if (!ok) return;
        await new Promise(r => setTimeout(r, 350));
      }}
      const vid = document.getElementById('laptop-video');
      if (vid.readyState < 2) {{
        await new Promise(r => setTimeout(r, 300));
      }}
      const vw = vid.videoWidth || 640;
      const vh = vid.videoHeight || 480;
      const targetW = 640;
      const targetH = 480;
      const targetAspect = targetW / targetH;
      const srcAspect = vw / vh;
      let sx = 0, sy = 0, sw = vw, sh = vh;
      if (srcAspect > targetAspect) {{
        sw = Math.round(vh * targetAspect);
        sx = Math.round((vw - sw) / 2);
      }} else if (srcAspect < targetAspect) {{
        sh = Math.round(vw / targetAspect);
        sy = Math.round((vh - sh) / 2);
      }}
      const canvas = document.createElement('canvas');
      canvas.width = targetW;
      canvas.height = targetH;
      canvas.getContext('2d').drawImage(vid, sx, sy, sw, sh, 0, 0, targetW, targetH);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92));
      const fd = new FormData();
      fd.append('file', blob, 'kamera_640x480.jpg');
      const res = await fetch('/api/v1/predict', {{ method: 'POST', body: fd }});
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Gagal memprediksi foto kamera');
      applyClassificationView(data, {{ keepVideoVisible: true, badgeLabel: getLocalCameraLabel() }});
      updateSourceInfo();
      showFeedback('');
    }}

    async function setBusyAndRun(fn) {{
      if (isBusy) return;
      isBusy = true;
      const btn = document.getElementById('btn-capture');
      const mBtn = document.getElementById('m-btn-capture');
      const dLbl = document.getElementById('btn-capture-label');
      const mLbl = document.getElementById('m-capture-label');
      const prevD = dLbl.textContent;
      const prevM = mLbl.textContent;
      btn.disabled = true;
      mBtn.disabled = true;
      dLbl.textContent = 'Memproses...';
      mLbl.textContent = 'Proses...';
      try {{
        await fn();
      }} catch (err) {{
        showFeedback(err.message, 'error');
      }} finally {{
        isBusy = false;
        btn.disabled = false;
        mBtn.disabled = false;
        dLbl.textContent = prevD;
        mLbl.textContent = prevM;
      }}
    }}

    async function captureAndPredict() {{
      if (currentSource === 'esp32') {{
        await setBusyAndRun(predictEsp32Once);
      }} else {{
        await setBusyAndRun(predictLaptopOnce);
      }}
    }}

    async function runSample(kind) {{
      stopLaptopCamera();
      await setBusyAndRun(async () => {{
        const res = await fetch('/api/v1/sample-predict/' + kind, {{ method: 'POST' }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Gagal menjalankan simulasi sampel');
        applyClassificationView(data, {{ badgeLabel: 'Sampel Uji' }});
        document.getElementById('info-source').textContent = data.filename || 'Sampel Uji';
        showFeedback('');
      }});
    }}

    async function runMonitoringTick() {{
      if (!isMonitoring) return;
      await captureAndPredict();
      if (!isMonitoring) return;
      countdown = 5;
      document.getElementById('btn-monitor-label').textContent = `Hentikan (${{countdown}} dtk)`;
      document.getElementById('m-mon-label').textContent = `Stop (${{countdown}} dtk)`;
      monitorTimer = setTimeout(runMonitoringTick, 5000);
    }}

    function toggleMonitoring() {{
      if (isMonitoring) {{
        stopMonitoring();
        return;
      }}
      isMonitoring = true;
      countdown = 5;
      const btn = document.getElementById('btn-monitor');
      const icon = document.getElementById('btn-monitor-icon');
      const label = document.getElementById('btn-monitor-label');
      const mBtn = document.getElementById('m-btn-monitor');
      const mIcon = document.getElementById('m-mon-icon');
      const mLabel = document.getElementById('m-mon-label');

      btn.className = 'btn btn-stop';
      icon.innerHTML = SVG_STOP;
      label.textContent = 'Hentikan (5 dtk)';
      mBtn.className = 'btn btn-stop';
      mIcon.innerHTML = SVG_STOP;
      mLabel.textContent = 'Stop (5 dtk)';

      countdownTimer = setInterval(() => {{
        if (!isMonitoring) return;
        if (countdown > 1) countdown -= 1;
        label.textContent = `Hentikan (${{countdown}} dtk)`;
        mLabel.textContent = `Stop (${{countdown}} dtk)`;
      }}, 1000);

      runMonitoringTick();
    }}

    document.getElementById('laptop-cam-select')?.addEventListener('change', () => {{
      if (laptopStream) startLaptopCamera();
    }});

    applyDeviceCameraLabels();
    window.matchMedia('(max-width: 639px)').addEventListener('change', applyDeviceCameraLabels);
    if (currentSource === 'laptop') checkCameraSecurityContext();
  </script>
</body>
</html>
"""
