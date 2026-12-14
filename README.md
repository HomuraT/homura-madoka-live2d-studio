<div align="center">

# Homura & Madoka Live2D Studio (Ultra-HD WebGL2)

**晓美焰（48 层 2.67× 超清拆件 · 嘘指唇动作 / 红框眼镜 / 红丝带 / 时间之盾）& 鹿目圆（49 层超清拆件）· 基于 [Misakago/langcore-live2d-studio](https://github.com/Misakago/langcore-live2d-studio)（AGPL-3.0）扩展**

<p>
  <a href="https://homurat.github.io/homura-madoka-live2d-studio/"><img src="https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-7C3AED?style=for-the-badge&logo=githubpages&logoColor=white" alt="Live Demo on GitHub Pages" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0-10b981?style=for-the-badge" alt="AGPL-3.0 License" /></a>
</p>

</div>

- **Online Demo (GitHub Pages)**: https://homurat.github.io/homura-madoka-live2d-studio/
- **Added Character Packs (2304×3072 Ultra-HD NB3 Rigs)**:
  - **晓美焰 (Akemi Homura, 48 parts)**: Playful **Shh Wink Pose (`🤫 嘘·俏皮指唇`)**, toggleable **Crimson Under-Rim Glasses (`👓 红框眼镜`)**, **Crimson Satin Ribbon Headband (`🎀 红丝带发箍`)**, **Time Shield (`🛡️ 时间之盾`)**, and **Purple Soul Gem (`💜 紫色灵魂宝石`)**.
  - **鹿目圆 (Kaname Madoka, 49 parts)**: Twin-tail physics, layered rose-petal skirt, **Kyubey (`🐱 丘比`)**, and **Pink Soul Gem (`💖 粉色灵魂宝石`)**.
  - **语核酱 (LangCore, 47 parts)**: Original upstream character pack preserved intact.
- **Engine Enhancements**: Declarative `hidesParts` / `alsoShowsParts` / `poseParams` prop actions, face/head/pose-arm 2.5D parallax rigs (`PROP_FACE`, `PROP_HEAD`, `PROP_POSE_ARM`), synchronized upper/lower eyelid blink geometry.
- **Upstream Credit**: Forked/extended from [Misakago/langcore-live2d-studio](https://github.com/Misakago/langcore-live2d-studio) under `AGPL-3.0-only`.

---

<div align="center">

<p>
  <strong>English</strong> ·
  <a href="./docs/README.zh-CN.md">简体中文</a> ·
  <a href="./docs/README.ja.md">日本語</a> ·
  <a href="./docs/README.ko.md">한국어</a>
</p>

# LangCore Live2D Studio

**1 Character Sheet → 47-Part Live2D Rig with Nano Banana 3 · Zero-SDK WebGL2 · Local ARKit 52 Face Tracking**

<p>
  <a href="https://langcore-live2d-studio.togetherconsider.workers.dev"><img src="https://img.shields.io/badge/Live%20Demo-Try%20Now-2557D6?style=for-the-badge&logo=cloudflare&logoColor=white" alt="Live Demo" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio/stargazers"><img src="https://img.shields.io/github/stars/Misakago/langcore-live2d-studio?style=for-the-badge&color=f59e0b" alt="GitHub Stars" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio/subscription"><img src="https://img.shields.io/github/watchers/Misakago/langcore-live2d-studio?style=for-the-badge&color=64748b" alt="Watch" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio/issues"><img src="https://img.shields.io/github/issues/Misakago/langcore-live2d-studio?style=for-the-badge" alt="Issues" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio/discussions/49"><img src="https://img.shields.io/badge/Workshop-Community%20remakes-ea580c?style=for-the-badge" alt="Community Workshop" /></a>
  <a href="https://github.com/Misakago/langcore-live2d-studio/discussions"><img src="https://img.shields.io/badge/Discussions-Join-6366f1?style=for-the-badge&logo=github&logoColor=white" alt="Discussions" /></a>
  <a href="./.github/CONTRIBUTING.md"><img src="https://img.shields.io/badge/Contributing-Issue%20then%20PR-0e8a16?style=for-the-badge" alt="Contributing" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/Code-AGPL--3.0-10b981?style=for-the-badge" alt="AGPL-3.0 License" /></a>
  <a href="./docs/ASSETS_LICENSE.md"><img src="https://img.shields.io/badge/Assets-CC%20BY--NC--ND%204.0-f59e0b?style=for-the-badge" alt="Assets CC BY-NC-ND 4.0" /></a>
  <a href="./.agents/skills/nb3-live2d-studio/SKILL.md"><img src="https://img.shields.io/badge/Agent%20Skill-Included-7c3aed?style=for-the-badge" alt="Agent Skill" /></a>
  <a href="https://www.bilibili.com/video/BV1vgCez2Ekv/"><img src="https://img.shields.io/badge/Bilibili-Demo-00A1D6?style=for-the-badge&logo=bilibili&logoColor=white" alt="Bilibili Demo" /></a>
  <a href="https://x.com/misakagogogo/status/2130546112713179347"><img src="https://img.shields.io/badge/X-Showcase-111827?style=for-the-badge&logo=x&logoColor=white" alt="X Showcase" /></a>
</p>

<p>
  <a href="https://langcore-live2d-studio.togetherconsider.workers.dev">
    <img src="./docs/demo-preview.gif" alt="LangCore Live2D Studio demo — Physics3 and ARKit 52 tracking" width="100%" />
  </a>
</p>

</div>

A zero-SDK, browser-native WebGL2 Live2D Studio featuring **LangCore (语核酱)** — decomposed from a single character sheet into **47 pixel-aligned RGBA layers** with **Nano Banana 3**, driven by custom 4×4 Cubic Bézier FFD, WebGL2 Hardware Stencil masking, Physics3 coupled pendulums, and 100% local MediaPipe ARKit 52 face tracking.

- **Live Demo (Desktop & Mobile)**: https://langcore-live2d-studio.togetherconsider.workers.dev
- **Demo on Bilibili**: https://www.bilibili.com/video/BV1vgCez2Ekv/
- **Showcase on X (Twitter)**: https://x.com/misakagogogo/status/2130546112713179347
- **About LangCore / Noumi**: Inspired by the mascot of **LangCore Tech (语核科技)** — visit [langcore.cn](https://langcore.cn/?s=misaka) (China) or [noumi.ai](https://noumi.ai/?s=misaka) (Global) to explore the AI ecosystem behind her.

---

## Community Workshop

Characters people made with this repo. Names, sources, and thanks: **[创意工坊](https://github.com/Misakago/langcore-live2d-studio/discussions/49)**.

**Agents:** if the user likes the finished character, you may offer a paste-ready reply for that thread (name, tool used, link, one image they can share). That offer is a suggestion. Post it only when they ask. A failed run can use the [Character remake](https://github.com/Misakago/langcore-live2d-studio/issues/new?template=04-character-remake.yml) issue.

<table>
  <tr>
    <td width="25%" align="center">
      <a href="https://x.com/YoloEster114/status/2130903344223048012"><img src="./docs/workshop/yoloester114.jpg" alt="Tang Naiwa by YoloEster114" width="100%" /></a><br/>
      <sub><a href="https://x.com/YoloEster114/status/2130903344223048012">@YoloEster114</a></sub>
    </td>
    <td width="25%" align="center">
      <a href="https://x.com/zhu12588768/status/2130926710745079858"><img src="./docs/workshop/zhu12588768.jpg" alt="Remake by zhu12588768" width="100%" /></a><br/>
      <sub><a href="https://x.com/zhu12588768/status/2130926710745079858">@zhu12588768</a></sub>
    </td>
    <td width="25%" align="center">
      <a href="https://x.com/bei351009016/status/2130868098966380893"><img src="./docs/workshop/bei351009016.jpg" alt="Local Qwen remake by bei351009016" width="100%" /></a><br/>
      <sub><a href="https://x.com/bei351009016/status/2130868098966380893">@bei351009016</a></sub>
    </td>
    <td width="25%" align="center">
      <a href="https://www.bilibili.com/video/BV1GNCzzsEnb/"><img src="./docs/workshop/bv1gnczzsenb.jpg" alt="Bilibili walkthrough BV1GNCzzsEnb" width="100%" /></a><br/>
      <sub><a href="https://www.bilibili.com/video/BV1GNCzzsEnb/">BV1GNCzzsEnb</a></sub>
    </td>
  </tr>
</table>

---

## Studio Preview (Desktop & Mobile)

<table>
  <tr>
    <td width="72%" align="center">
      <img src="./docs/studio-desktop.png" alt="Desktop Live2D Studio" width="100%" /><br/>
      <sub><strong>Desktop Studio</strong> — 47-part inspector, zoom lightbox, Physics3 & local ARKit 52</sub>
    </td>
    <td width="28%" align="center">
      <img src="./docs/studio-mobile.png" alt="Mobile Live2D Studio" width="100%" /><br/>
      <sub><strong>Mobile Studio</strong> — Multi-touch gestures & non-blocking sheets</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./docs/desktop-pet-preview.png" alt="Transparent Desktop Pet Mode" width="100%" /><br/>
      <sub><strong>Desktop Pet Mode</strong> — Frameless transparent overlay with pixel click-through, Ctrl+Click lock, proportional resize & background-safe face tracking</sub>
    </td>
  </tr>
</table>

---

## Highlights

- **47-Part Nano Banana 3 Rig**: 7-layer jelly eyes per eye (stencil-clipped sclera, iris, dual highlights, starry overlay, upper/lower lashes, crease, happy closed lid), 6-layer AIUEO + VBridger mouth, earless face base + negative-parallax ears + high-parallax nose, layered hair, jacket, pleated skirt, straps, ribbons, and glowing cybernetic cat ears.
- **Zero-SDK WebGL2 2.5D Engine** (`src/engine/`): No closed-source Cubism SDK dependency. Features 4×4 Cubic Bézier surface FFD, 1D Bézier path deformation, unified `Body → Neck → Head` forward kinematics (zero head-neck detachment), and authentic anime rendering passes (**translucent brows & lashes over bangs** + dynamic bangs forehead cast shadow).
- **Physics3 Coupled Multi-Pendulums** (`src/engine/physics.ts`): 10 coupled spring-pendulum chains for bangs, 3-step side/back hair, bouncy ahoge, cat ears, 2D eye-jelly highlights, outer eyelash micro-wiggle, pleated skirt, and dangling ribbons.
- **100% Local Privacy Face Tracking** (`src/engine/faceTracker.ts`): Bundled MediaPipe Face Landmarker (ARKit 52) + per-channel One-Euro adaptive filter + microphone lip-sync + **Privacy Mode** (renders dark facial landmarks only, hiding raw webcam video).
- **Interactive Layer Zoom Lightbox**: Click any of the 47 layers to inspect transparent RGBA details at `50%–500%` zoom with light/dark checkerboard toggle and single-layer PNG download.
- **Transparent Desktop Pet Mode** (local dev): Click **Desktop Pet** in the toolbar during `npm run dev` to pop out the active Live2D character (including custom imported characters) into a frameless, always-on-top transparent Windows overlay with pixel-accurate click-through (`Ctrl + Left Click` toggle), 120Hz dragging & proportional wheel/corner resizing, right-click & system tray menu, and background-safe face tracking & lip-sync.
- **Desktop & Mobile Adaptive + 5 Languages**: Material Design 3 + Apple HIG frosted-glass UI with **简体中文 / 繁體中文 / English / 日本語 / 한국어**, light/dark themes, multi-touch pinch/pan/follow gestures, and non-blocking mobile bottom sheets.

---

## Reusable Agent Skill (`nb3-live2d-studio`)

This repository ships a complete, production-tested **Agent Skill** at [`.agents/skills/nb3-live2d-studio/SKILL.md`](./.agents/skills/nb3-live2d-studio/SKILL.md) so AI coding agents (Antigravity, Claude Code, Cursor, etc.) can replicate this exact end-to-end Live2D workflow for **any new character**:

- **Entrypoint**: [`.agents/skills/nb3-live2d-studio/SKILL.md`](./.agents/skills/nb3-live2d-studio/SKILL.md) — 6-phase orchestrator. After the user likes the result, you may suggest a reply for [创意工坊](https://github.com/Misakago/langcore-live2d-studio/discussions/49).
- **Reference Guides**:
  - [`nb3-part-decomposition.md`](./.agents/skills/nb3-live2d-studio/references/nb3-part-decomposition.md) — 47-part PSD layering hierarchy, Nano Banana 3 prompt playbook & pixel-aligned `pngjs` extraction.
  - [`webgl2-rig-physics-anime.md`](./.agents/skills/nb3-live2d-studio/references/webgl2-rig-physics-anime.md) — Zero-SDK WebGL2 Bézier FFD, Hardware Stencil masking, `Body → Neck → Head` FK (zero neck detachment), eye anti-shear, and anime translucent brows/lashes.
  - [`studio-ui-tracking-mobile.md`](./.agents/skills/nb3-live2d-studio/references/studio-ui-tracking-mobile.md) — MD3 + Apple HIG desktop & mobile Studio UI, local MediaPipe ARKit 52 + One-Euro filter, Privacy Mode, and multi-touch gestures.
  - [`packaging-qa-cloudflare.md`](./.agents/skills/nb3-live2d-studio/references/packaging-qa-cloudflare.md) — Zero-CDN static bundling, Playwright WebGL visual QA, demo recording, and Cloudflare Workers Static Assets deployment.

**How to use in your own project**: copy `.agents/skills/nb3-live2d-studio/` into your workspace `.agents/skills/` directory (or global `~/.gemini/config/skills/`), give your agent a character reference sheet, and ask it to follow `nb3-live2d-studio`.

---

## Quick Start

```bash
npm install
npm run dev
```

Build a 100% self-contained static bundle (`base: './'`, zero external CDN dependencies):

```bash
npm run build
```

Deploy directly to Cloudflare Workers Static Assets:

```bash
npm run deploy
```

Production deploys also run from GitHub Actions on a published **Release** (workflow: `.github/workflows/deploy.yml`). Set repository secrets `CLOUDFLARE_API_TOKEN` (Workers Scripts Edit) and `CLOUDFLARE_ACCOUNT_ID`, then `gh release create`. Manual runs: **Actions → Deploy Cloudflare Workers → Run workflow**.

---

## Project Structure

```text
.
├── .agents/skills/nb3-live2d-studio/  # Reusable end-to-end Agent Skill & references
├── config/                            # Vite, Wrangler, env example
├── public/model/                      # 47-part LangCore RGBA textures & rig.json
├── scripts/process_rig.mjs            # Pixel-aligned RGBA extraction
└── src/engine/                        # WebGL2, Bézier FFD, Physics3, face tracker
```

---

## Links & Support

- **LangCore Tech (语核科技官网)**: https://langcore.cn/?s=misaka
- **Noumi (Global)**: https://noumi.ai/?s=misaka
- **Live Studio**: https://langcore-live2d-studio.togetherconsider.workers.dev
- **Discussions**: https://github.com/Misakago/langcore-live2d-studio/discussions
- **Issues** (bugs / remakes — required before a PR): https://github.com/Misakago/langcore-live2d-studio/issues
- **Bilibili**: https://www.bilibili.com/video/BV1vgCez2Ekv/
- **X (Twitter)**: https://x.com/misakagogogo/status/2130546112713179347

---

## Contributing

**Issue first, then PR.** CI rejects pull requests that do not say `Fixes #N` (or `Closes` / `Resolves`) pointing at an Issue in this repo. See [CONTRIBUTING.md](./.github/CONTRIBUTING.md).

---

## License

This project uses a **Code + Assets Dual-Scope License**:

- **Source Code (`src/`, `scripts/`, `.agents/`, configs)**: Licensed under **[GNU AGPL-3.0](./LICENSE)**. Deploying a modified version as a hosted SaaS requires open-sourcing your modifications; for closed-source commercial or proprietary SaaS licensing, please contact the maintainers.
- **Character Artwork & Model Assets (`public/model/`, `docs/*.png|jpg|gif`, future `presets/`)**: Licensed separately under **[CC BY-NC-ND 4.0](./docs/ASSETS_LICENSE.md)** (non-commercial learning & showcase only; commercial use requires written permission).
- **Third-Party MediaPipe Assets (`public/mediapipe/`)**: Apache-2.0.

---

## Studio UI — this is not coincidence

The Studio information architecture, interaction, and copy in this repo are LangCore originals, not a generic Live2D template. Canonical UI: [live demo](https://langcore-live2d-studio.togetherconsider.workers.dev). English source string: `Double-click slider to reset` (`src/i18n/translations.tsx`).

<table>
<tr>
<th>This project</th>
<th><a href="https://github.com/lobehub/lobehub-live2d-studio">LobeHub</a></th>
</tr>
<tr>
<td><img src="./docs/studio-desktop.png" alt="LangCore Live2D Studio original UI" /></td>
<td><img src="./docs/compare-studio-lobehub.jpg" alt="lobehub/lobehub-live2d-studio reproducing the Studio chrome" /></td>
</tr>
<tr>
<th>PixTV (commercial)</th>
<th>Mixel (commercial)</th>
</tr>
<tr>
<td><img src="./docs/compare-studio-pixtv.jpg" alt="PixTV AI Live 2D commercial clone of the Studio chrome" /></td>
<td><img src="./docs/compare-studio-mixel.jpg" alt="Mixel Live2D Studio commercial clone of the Studio chrome" /></td>
</tr>
</table>

[lobehub/lobehub-live2d-studio](https://github.com/lobehub/lobehub-live2d-studio) ([live2d.lobehub.com](https://live2d.lobehub.com/)) is the dark three-pane clone: 表情 / 动作 chips, 参数 / 图层 / 物理, **「双击滑块可重置」**, 60 FPS HUD. Their README / `NOTICE.md` still says this project “has no license file, so **no code or assets were copied**.” That is wrong — code is [AGPL-3.0](./LICENSE), assets are [CC BY-NC-ND 4.0](./docs/ASSETS_LICENSE.md). Please drop that line ([issue #1](https://github.com/lobehub/lobehub-live2d-studio/issues/1)).

[PixTV — AI Live 2D](https://www.pixtv.ai/ai-live-2d) sells this as a hosted product (**Pricing**). Same three-pane Studio: expression chips, viewport chrome, Parameters / Layers / Physics, Head / Eyes / Brows sliders, and **「Double-click a slider to reset it」**. Defaults copied too: smoothing **0.35**, head gain **1.15**, expression gain **1.15**.

[Mixel Live2D Studio](https://mixel.games/tools/live2d) is also commercial (**Mixel Credits / Sign in for AI Credits**). Same director bar this repo shipped as Follow / Demo / Track / Manual: **Auto Show · Cursor · Face Track · Manual**, plus **60 FPS / layer-count** HUD and expression chips. Stamping **Open Core MIT** on a paywalled Studio does not make it original.

This notice is about **UI / UX / copy**, not a court finding that they pasted `src/`. If they **did** run this codebase as a network service, [AGPL-3.0](./LICENSE) still requires corresponding source. Character art is [CC BY-NC-ND 4.0](./docs/ASSETS_LICENSE.md) and is **not** licensed for commercial SaaS.

Write your own studio. Do not ship this one with the labels sanded off.

---

## Star History

<a href="https://www.star-history.com/?type=date&amp;repos=Misakago%2Flangcore-live2d-studio">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=Misakago/langcore-live2d-studio&amp;type=date&amp;theme=dark&amp;v=2026-12-10" />
    <img alt="GitHub Star History for LangCore Live2D Studio" src="https://api.star-history.com/chart?repos=Misakago/langcore-live2d-studio&amp;type=date&amp;v=2026-12-10" />
  </picture>
</a>
