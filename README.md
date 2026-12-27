# neurolife

An evolution sandbox on WebGPU: 10,000 creatures with a small neural-network brain (layers 9-9-6) move, eat, age and die on a field with up to 100,000 food items. The simulation runs in a compute shader.

Demo: <https://vishota.github.io/sepaneuros/> (needs a browser with WebGPU, such as a recent Chrome or Edge).

```sh
pnpm install
pnpm dev
pnpm build       # one self-contained HTML file
```

An experiment from February 2026. The simulation and the shaders are in `src/Simulation.ts`; the brain layers and the number of creatures are set in `src/main.ts`.

README written with AI assistance.
