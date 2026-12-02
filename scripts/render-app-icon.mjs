/**
 * Render `assets/icons/icon*.svg` into the ten `assets/icons/png/*.png` slots.
 *
 * The artwork is flat (no SVG filters), so headless Chrome renders it
 * faithfully. Chrome will not honour a viewport below roughly 256 px, so every
 * tier is rendered at 1024 and downscaled with `sips` to its slot. That is not
 * the "shrunken master" trap: the small slots come from their own drawings
 * (`icon-16.svg`, `icon-32.svg`), built to survive at that size.
 *
 *   | slot                     | px   | source      |
 *   |--------------------------|------|-------------|
 *   | icon_16x16               | 16   | icon-16.svg |
 *   | icon_16x16@2x            | 32   | icon-16.svg |
 *   | icon_32x32               | 32   | icon-32.svg |
 *   | icon_32x32@2x            | 64   | icon-32.svg |
 *   | icon_128x128 and larger  | 128+ | icon.svg    |
 *
 * Usage (then `scripts/pack-app-icon.mjs` packs and validates):
 *
 *     make app-icon
 */
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, "..");
const icons = join(repo, "assets", "icons");
const out = join(icons, "png");
const staging = join(repo, "build", "icon", "render");

const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
if (!existsSync(CHROME)) {
  throw new Error(`Google Chrome not found at ${CHROME}; set CHROME to its binary.`);
}

/** [pixels, slot name, source tier]. */
const SLOTS = [
  [16, "icon_16x16.png", "icon-16.svg"],
  [32, "icon_16x16@2x.png", "icon-16.svg"],
  [32, "icon_32x32.png", "icon-32.svg"],
  [64, "icon_32x32@2x.png", "icon-32.svg"],
  [128, "icon_128x128.png", "icon.svg"],
  [256, "icon_128x128@2x.png", "icon.svg"],
  [256, "icon_256x256.png", "icon.svg"],
  [512, "icon_256x256@2x.png", "icon.svg"],
  [512, "icon_512x512.png", "icon.svg"],
  [1024, "icon_512x512@2x.png", "icon.svg"],
];

rmSync(staging, { recursive: true, force: true });
mkdirSync(staging, { recursive: true });
mkdirSync(out, { recursive: true });

const rendered = new Map();
for (const tier of new Set(SLOTS.map(([, , svg]) => svg))) {
  const png = join(staging, tier.replace(/\.svg$/, ".png"));
  execFileSync(
    CHROME,
    [
      "--headless=new",
      "--disable-gpu",
      "--hide-scrollbars",
      // Transparent page: the squircle's corners come from the artwork's alpha.
      "--default-background-color=00000000",
      "--window-size=1024,1024",
      `--screenshot=${png}`,
      pathToFileURL(join(icons, tier)).href,
    ],
    { stdio: "ignore" },
  );
  if (!existsSync(png)) throw new Error(`Chrome produced no render for ${tier}`);
  rendered.set(tier, png);
  console.log(`✓ ${tier} rendered at 1024`);
}

for (const [size, name, tier] of SLOTS) {
  execFileSync("sips", ["-z", String(size), String(size), rendered.get(tier), "--out", join(out, name)], {
    stdio: "ignore",
  });
}
console.log(`✓ ${SLOTS.length} slots written to ${out}`);
