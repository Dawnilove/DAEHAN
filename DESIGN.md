# DAEHAN-Najeon OS Design System (`DESIGN.md`)

> Visual identity, vector icon grammar, and Ubuntu 24.04.5 LTS / GNOME Shell 46.0 desktop, boot (Plymouth), and login (GDM3) theme specification for **HPE-BrainOS — DAEHAN (대한) v3.1**.
> Direction: **Option A — Obsidian Lacquer & Jade Najeon (흑칠 청옥 자개 · 모던 리눅스)** with **Phoenix Embracing Taegeuk (태극을 감싼 봉황)** emblem and luminous mother-of-pearl light-reflection sheen.
> Pure visual/theme layer only: zero edits to Rust OS runtime crates (`crates/`).

## 1. Compact Token Skeleton (`D-01` + WCAG AA Audited `B-01`)

| Token | Value | Contrast / Usage Rule |
|---|---|---|
| `bg-0` (Obsidian Lacquer Base) | `#0B0E11` | Root background, Plymouth backdrop, GNOME top bar (`rgba(11,14,17,0.88)`), primary dark canvas |
| `bg-1` (Lacquer Card / Window) | `#13181E` | GTK window/card/dialog surface, sidebar (`@sidebar_bg_color`), GNOME Quick Settings & OSD |
| `bg-2` (Elevated / Popover / Plate) | `#1B232C` | Hover surface, headerbar, icon squircle baseplate (`#141A21`–`#1B232C`), `@secondary_sidebar_bg_color` |
| `fg-1` (Pearl White Primary Text) | `#E6F2EE` | Primary text on `bg-0`/`bg-1`/`bg-2` (`>13.5:1` WCAG AAA) |
| `fg-2` (Celadon Muted Text) | `#9AB0AC` | Secondary labels, captions, placeholders (`>=7.1:1` on `bg-1` WCAG AAA) |
| `border-hairline` | `#26323D` | 1px subtle structural divider (`bg-1`/`bg-2` separation) |
| `border-interactive` | `#4A5D6E` | Input fields, unfocused buttons, checkboxes (`M-05`: visible control affordance) |
| `accent-jade` (`@accent_bg_color`) | `#3EC9B0` | Active focus ring, selected tab/toggle, Dock active pill, progress highlight |
| `accent-fg` (`@accent_fg_color`) | `#0B0E11` | **Mandatory dark ink on `#3EC9B0`/`#C9B27C` (`9.39:1` AA+; NEVER white text `B-01`)** |
| `accent-gold` (Pale Najeon Gold) | `#C9B27C` | Hairline inlay accents, emblem trim, progress end-cap, highlight badges (text ink `#0B0E11`) |
| `status-ok` | `#3EC9B0` | Healthy daemon/service/active telemetry (`>=8.8:1` on `bg-0`) |
| `status-warn` | `#E0B866` | Warning/pressure state (`>=9.7:1` on `bg-0`) |
| `status-err` (`@error_color`) | `#E26D67` | Error/destructive/fail-closed text & badges (`>=5.4:1` on `bg-1`; NEVER `#B8403A` for small dark-bg text `B-01`) |
| `status-stale` | `#7E919B` | Stale/offline/idle muted indicator (`>=5.2:1` on `bg-0`) |
| `emblem-crimson` / `emblem-indigo` | `#B8403A` / `#245A73` | **Strictly reserved for Taegeuk graphic fill inside emblem ONLY — NEVER for UI text (`B-01`)** |
| `font-stack` | `"Noto Sans CJK KR", "Ubuntu Sans", "Cantarell", sans-serif` + `"JetBrains Mono", "Ubuntu Mono", monospace` | Offline-safe Korean typography (`word-break: keep-all` in web/HTML; `font-feature-settings: "tnum" 1` scoped strictly to numeric/clock/telemetry labels `M-05`) |
| `spacing` / `radius` / `motion` | `4 / 8 / 16 / 24 px` · `radius 6 / 10 / 14 px` · `<=150ms ease-out` (`prefers-reduced-motion` compliant) | Disciplined Linux engineering density; zero gratuitous bounce/pulse |

## 2. Five-State & Anti-Slop Discipline (`D-02`)
- **States**: Every themed widget & preview component must clearly differentiate `Default`, `Hover/Focus` (visible `2px` `#3EC9B0` keyboard focus ring), `Active/Selected`, `Disabled/Empty`, and `Error/Warning` (`#E26D67` / `#E0B866`).
- **Explicit Bans**: No purple/magenta gradients, no cyberpunk neon haze, no emoji icons in system UI chrome, no card-in-card clutter, no `GTK_THEME` environment variable hacks (`M-05`).
- **Allowed Authentic Najeon Sheen**: Controlled diagonal pearlescent sheen gradients (celadon `#3EC9B0` -> turquoise `#2A9D8F` -> pearl `#E6F2EE` -> pale gold `#C9B27C` hairline) and soft radial nacre glow **strictly on the Hero OS Emblem** (as explicitly requested by the user) while keeping operational UI surfaces crisp and matte-satin.

## 3. Master Visual Assets & Vectorization Contract

### 3.1 OS Emblem — Phoenix Embracing Taegeuk (`branding/svg/`)
Reference concepts: `branding/concepts/logo_phoenix_taegeuk_v2_nacre_glow.jpg` (luminous nacre glow hero) & `logo_phoenix_taegeuk_v1_matte.jpg` (geometry reference).
Must be authored as **3 clean, hand-crafted geometric SVGs** (`M-01`):
1. `daehan-logo-hero.svg` (`viewBox="0 0 512 512"`, `< 24 KB`):
   - Central Taegeuk strictly centered at `(256, 256)` for balanced symmetry across GDM/Plymouth/About.
   - Symmetric circular embrace of geometric Korean Phoenix wings and tail plumes with faceted mother-of-pearl (`#3EC9B0`, `#2A9D8F`, `#7FE3D2`, `#DCECE8`, `#E6F2EE`) inlays, pale gold (`#C9B27C`) dividing lines, diagonal pearlescent light-reflection sheen gradient, subtle `<filter>` nacre ambient halo glow, and satin lacquer Taegeuk sheen (not glossy plastic).
2. `daehan-logo-48.svg` (`viewBox="0 0 48 48"`, `< 8 KB`):
   - Simplified crisp vector (`<= 14` mother-of-pearl facets, gold dividing lines `>= 1.25px`, zero `<filter>` blur) for dock, launcher, and app headers.
3. `daehan-logo-symbolic.svg` (`viewBox="0 0 16 16"`, `< 3 KB`):
   - Monochrome `currentColor` (`#E6F2EE` default) crisp silhouette (`<= 4` distinct outer feather islands + centered Taegeuk with top/bottom opacity contrast `1.0` / `0.45`) legible at `16px` and `24px`.

### 3.2 Identity Wallpaper (`theme/wallpapers/`)
Reference concept: `branding/concepts/wallpaper_najeon_dark_16x9.jpg`.
- **Mandatory Master Upgrade (`B-02` + `M-02`)**: Export `daehan-najeon-dark-1920x1080.png` (and `daehan-najeon-dark-3840x2160.png` or `2560x1440.png` lossless PNG) from the approved concept with:
  - High-quality Lanczos upscale + subtle detail sharpening (`>= 1920x1080`, lossless PNG, zero JPEG artifacts).
  - `±1.5/255` blue-noise / triangular dithering across dark obsidian zones to eliminate 8-bit 27-step gradient banding (`B-02`).
  - Gentle radial/corner soft vignette over bottom-right DING zone (`x > 88%`, `y > 60%`) keeping luminance `<= 75` so Ubuntu desktop icons remain legible (`M-02`), while preserving top bar (`y < 4%`) and left dock (`x < 6%`) dark calm contrast.
  - Also export a companion `daehan-najeon-gdm-blur.png` (softly darkened obsidian backdrop for GDM3 login readability) and Plymouth `logo-256.png` / `logo-128.png` rendered cleanly from `daehan-logo-hero.svg`.

### 3.3 Linux Default Icon Theme (`theme/icons/Daehan-Najeon/`)
Reference concept: `branding/concepts/icon_board_najeon_4x2.jpg`.
- **Spec**: FreeDesktop Icon Theme Specification (`index.theme`, `Inherits=Adwaita,hicolor`, `scalable/apps`, `scalable/places`, `scalable/status`, `scalable/actions`, `symbolic/apps`, `symbolic/status`).
- **5-Category Traditional Najeon Accent System (`M-03`)** — prevents monochrome teal soup on Ubuntu Dock while preserving cohesive obsidian+najeon craft:
  1. **Core System & Dev** (Terminal, Files/Nautilus, Settings, System Monitor, Disks, Logs): **Celadon Jade (`#3EC9B0` / `#2A9D8F`)**
  2. **Documents & Knowledge** (Text Editor, Code/IDE, Calculator, Calendar, Help/Yelp): **Pearl White & Pale Celadon (`#E6F2EE` / `#A8D8CE`)**
  3. **Packages & Creative Tools** (Software/Snap Store, Archive, Image Viewer/Loupe, App Grid, Tweaks): **Pale Najeon Gold (`#C9B27C` / `#E0B866`)**
  4. **Web & Comms** (Firefox/Browser, Mail/Evolution/Thunderbird, Network/Remote): **Celadon Indigo & Teal (`#4FA3C7` / `#3EC9B0`)**
  5. **Media & Alerts** (Music/Rhythmbox, Video, Camera, Trash/Security): **Lacquer Coral/Vermilion Accent (`#E26D67` / `#D67B66` highlight facets with pearl contrast)**
- **Geometry Discipline (`M-04`)**:
  - `scalable/apps/*.svg`: Unified `64x64` `viewBox` (`<= 12 KB` each), obsidian lacquer squircle baseplate (`x=4 y=4 width=56 height=56 rx=14`, `#141A21` fill + `1px` `#2A3B45` pearl-jade hairline rim), glyph centered within `16–18%` internal padding, crisp faceted najeon polygons.
  - `scalable/places/*.svg` (Folders, Home, Desktop, Downloads, Documents, Trash): **NO outer squircle baseplate (`M-04`)** — direct obsidian-lacquer & jade-inlaid folder silhouette so folders stay visually distinct from apps.
  - `symbolic/*/*.svg`: `16x16` `viewBox`, clean monochrome `currentColor` paths (`stroke-width >= 1.5`).
  - **Ubuntu 24.04 Snap/Desktop Aliases (`N-01`)**: Provide symlink or alias mappings in `scalable/apps/` for `firefox`, `firefox_firefox`, `snap-store`, `ubuntu-software`, `org.gnome.Nautilus`, `org.gnome.Terminal`, `org.gnome.Settings`, `org.gnome.TextEditor`, `org.gnome.SystemMonitor`, `org.gnome.Calculator`, `org.gnome.Calendar`, `org.gnome.Loupe`, `org.gnome.Evolution`, `thunderbird`, `org.gnome.Rhythmbox3`, `libreoffice-writer`, `yelp`, `view-app-grid-symbolic`, `distributor-logo`, `ubuntu-logo-icon`.

## 4. GNOME Shell 46, GTK4/libadwaita, GTK3, Plymouth & GDM3 Rules (`M-05` + `N-02`)
- **GTK4 / libadwaita 1.5 (`theme/gtk-4.0/gtk.css`)**:
  - Override standard `@define-color` variables (`window_bg_color`, `window_fg_color`, `view_bg_color`, `view_fg_color`, `headerbar_bg_color`, `headerbar_fg_color`, `card_bg_color`, `card_fg_color`, `popover_bg_color`, `popover_fg_color`, `dialog_bg_color`, `dialog_fg_color`, `sidebar_bg_color`, `sidebar_fg_color`, `secondary_sidebar_bg_color`, `secondary_sidebar_fg_color`, `accent_bg_color`, `accent_fg_color`, `accent_color`, `success_color`, `warning_color`, `error_color`, `destructive_bg_color`, `destructive_fg_color`).
  - Keep libadwaita structural padding/layout intact; add subtle `1px` `#26323D` hairlines, `#4A5D6E` interactive control borders, and `2px solid #3EC9B0` `:focus-visible` outline.
  - NEVER export `GTK_THEME` in shell profiles.
- **GTK3 (`theme/gtk-3.0/gtk.css`)**: Mirror the same obsidian lacquer + jade najeon palette for legacy GTK3 apps cleanly.
- **GNOME Shell 46 (`theme/gnome-shell/gnome-shell.css`)**:
  - Top bar `#panel`: `rgba(11, 14, 17, 0.88)` + `border-bottom: 1px solid rgba(62, 201, 176, 0.22)`, crisp `#E6F2EE` text, `tnum` scoped to clock/indicators.
  - Ubuntu Dock (`#dashtodockContainer` + `dconf` sync in `install.sh` `N-02`): obsidian lacquer pill (`rgba(19, 24, 30, 0.86)`), `1px` `#26323D` border, `#3EC9B0` running dot/indicator.
  - Quick Settings, Calendar popover, Notifications, OSD, Alt-Tab switcher, App Grid & Overview: unified `#13181E` / `#1B232C` lacquer cards with `#26323D` hairlines and `#3EC9B0` active highlight (`#0B0E11` active text ink).
  - Note: Requires `user-theme@gnome-shell-extensions.gcampax.github.com` for GNOME Shell CSS; `install.sh` checks availability gracefully and documents enablement without breaking anything if missing.
- **Plymouth Boot Theme (`theme/plymouth/daehan-najeon/`)**:
  - `two-step` module (`daehan-najeon.plymouth`) with solid `#0B0E11` obsidian background, crisp static PNG Phoenix-Taegeuk logo (`logo-256.png`), and clean `2px` celadon-to-pale-gold progress bar (`M-05`: NO per-frame alpha breathing animation to prevent Plymouth flicker/tearing).
- **GDM3 Login Theme (`theme/gdm3/`)**:
  - Safe non-destructive `gdm3` theme build & apply script (extracts existing Ubuntu 24.04 Yaru/GNOME shell gresource, appends `daehan-gdm3.css` dark obsidian lacquer login card + Phoenix emblem + blurred najeon backdrop, backs up original `gnome-shell-theme.gresource` with timestamp before swap, sets `0644` permissions, and provides 1-command exact restoration in `uninstall.sh`).
  - Strictly gated behind `--with-system` flag (`sudo` required; NEVER executed automatically without explicit user approval).
