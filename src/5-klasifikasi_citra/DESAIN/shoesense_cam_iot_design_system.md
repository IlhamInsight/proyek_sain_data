---
name: "ShoeSense-CAM IoT"
description: "Natural, modern light-first IoT computer vision interface for binary shoe rack tidiness classification (Rapi vs Tidak Rapi)."
---

## Overview

ShoeSense-CAM IoT uses a **natural, modern** light-mode palette inspired by warm linen, stone, and deep forest pine. Instead of dark neon tech dashboards, it centers the 4:3 camera feed in an uncluttered, calm workspace where every button and status cue has one clear job: switching between **ESP32-CAM** and **Kamera Laptop**, capturing or monitoring in 5-second intervals, and clearly showing **Rapi** or **Tidak Rapi** without distracting accuracy numbers or extra boxes.

## Colors

Warm stone-linen surfaces (`#FBF9F4` to `#EAE8E3`) provide effortless daylight readability, paired with deep forest pine (`#1E4D3B`) for primary actions, soft sage (`#D3E7DB`) for **Rapi**, and warm terracotta-red (`#FFDAD6` / `#93000A`) for **Tidak Rapi** and hardware LED alerts.

```yaml
colors:
  success: "#0A786A"
  on-success: "#FFFFFF"
  success-container: "#D2F2EC"
  on-success-container: "#064E45"
  warning: "#B45309"
  on-warning: "#FFFFFF"
  warning-container: "#FEF3C7"
  on-warning-container: "#78350F"
  light:
    primary: "#0056B3"
    on-primary: "#FFFFFF"
    primary-container: "#0066CC"
    on-primary-container: "#FFFFFF"
    secondary: "#3B627A"
    on-secondary: "#FFFFFF"
    secondary-container: "#D6EAF8"
    on-secondary-container: "#12344D"
    tertiary: "#4C2120"
    on-tertiary: "#FFFFFF"
    tertiary-container: "#673735"
    on-tertiary-container: "#FFFFFF"
    error: "#BA1A1A"
    on-error: "#FFFFFF"
    error-container: "#FFDAD6"
    on-error-container: "#93000A"
    background: "#F5F8FA"
    on-background: "#161B22"
    surface: "#F5F8FA"
    surface-dim: "#D7E0E8"
    surface-bright: "#F5F8FA"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#EFF4F8"
    surface-container: "#E8EFF5"
    surface-container-high: "#E1EAF2"
    surface-container-highest: "#D8E3ED"
    on-surface: "#161B22"
    surface-variant: "#D9E8E5"
    on-surface-variant: "#414E57"
    outline: "#6E7B85"
    outline-variant: "#C2D1DC"
    inverse-surface: "#283038"
    inverse-on-surface: "#EFF4F8"
    inverse-primary: "#9CCBFF"
  dark:
    primary: "#A0D1B9"
    on-primary: "#033827"
    primary-container: "#1E4D3B"
    on-primary-container: "#FFFFFF"
    secondary: "#B7CBC0"
    on-secondary: "#23342C"
    secondary-container: "#394B42"
    on-secondary-container: "#E1F6E9"
    tertiary: "#FAB5B1"
    on-tertiary: "#4F2322"
    tertiary-container: "#673735"
    on-tertiary-container: "#FFEDEB"
    error: "#FFB4AB"
    on-error: "#690005"
    error-container: "#93000A"
    on-error-container: "#FFDAD6"
    background: "#131411"
    on-background: "#E4E2DD"
    surface: "#131411"
    surface-dim: "#131411"
    surface-bright: "#393936"
    surface-container-lowest: "#0E0E0C"
    surface-container-low: "#1B1C19"
    surface-container: "#1F201D"
    surface-container-high: "#2A2A27"
    surface-container-highest: "#353532"
    on-surface: "#E4E2DD"
    surface-variant: "#414944"
    on-surface-variant: "#C0C9C2"
    outline: "#8A938D"
    outline-variant: "#414944"
    inverse-surface: "#E4E2DD"
    inverse-on-surface: "#30312E"
    inverse-primary: "#396754"
```

## Typography

**Space Grotesk** for clean geometric headings, **Geist** for readable UI controls, and **Geist Mono** for device endpoints (`192.168.4.1`) and camera dimensions (`640 × 480 px`).

```yaml
typography:
  display-lg:
    fontFamily: "Space Grotesk"
    fontSize: 36px
    fontWeight: 700
    lineHeight: 42px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Space Grotesk"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 34px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Space Grotesk"
    fontSize: 24px
    fontWeight: 700
    lineHeight: 30px
    letterSpacing: -0.25px
  headline-lg-mobile:
    fontFamily: "Space Grotesk"
    fontSize: 20px
    fontWeight: 700
    lineHeight: 26px
    letterSpacing: -0.2px
  title-lg:
    fontFamily: "Space Grotesk"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: -0.1px
  title-md:
    fontFamily: "Geist"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 22px
    letterSpacing: 0px
  body-md:
    fontFamily: "Geist"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Geist"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Geist"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0px
  label-md:
    fontFamily: "Geist"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.1px
  label-sm:
    fontFamily: "Geist"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0.1px
  mono-md:
    fontFamily: "Geist Mono"
    fontSize: 14px
    fontWeight: 500
    lineHeight: 20px
    letterSpacing: 0px
  mono-sm:
    fontFamily: "Geist Mono"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

Single-column centered stage (`max-w-3xl` on desktop, fluid `px-gutter-md` on mobile). The 4:3 camera preview sits dead-center above the mapped action buttons (`Ambil Foto & Prediksi` and `Pantau 5 dtk`), with minimal typographic metadata below—avoiding unnecessary boxed cards.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 48px
  page-margin: 24px
```

## Elevation & Depth

Subtle tonal contrast between the warm linen canvas (`#FBF9F4`), clean white camera frame (`#FFFFFF`), and soft stone outlines (`#C0C9C2`). No heavy drop shadows or unnecessary nested boxes.

## Shapes

Clean, approachable radii: `md` (`12px`) for buttons and inputs, `xl` (`20px`) for the centered 4:3 camera stage, and `full` (`9999px`) for classification pills and segmented source toggles.

```yaml
rounded:
  sm: 6px
  DEFAULT: 8px
  md: 12px
  lg: 16px
  xl: 20px
  full: 9999px
```

## Motion & Micro-interaction

Fast, tactile transitions (`120ms` ease-out) for button states and source switching; `220ms` ease-in for classification verdict pills.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
  surface-exit:
    duration: 150ms
    delay: 0ms
    timingFunction: cubic-bezier(0.3, 0, 1, 1)
```

## Voice & Content Strategy

- **Focus:** Strictly binary classification copy (**Rapi** / **Tidak Rapi**), camera source (**ESP32-CAM** / **Kamera Laptop**), and hardware **LED ESP32** state—no accuracy percentages or unnecessary filler text.
