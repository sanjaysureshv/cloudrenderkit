# Sample Three.js / HyperFrames Composition

Minimal self-contained scene for testing `cloudrenderkit pack`, `inspect`, `split`, `render local --dry-run`, and headless Chromium EGL capture.

```bash
cloudrenderkit pack examples/sample_threejs_comp -o sample_threejs_kaggle.zip --target kaggle --width 1280 --height 720 --fps 30 --frame-start 1 --frame-end 90 --chunks 2
cloudrenderkit inspect sample_threejs_kaggle.zip
cloudrenderkit render local sample_threejs_kaggle.zip --output-dir out/frames --gpus 0,1 --dry-run
```

For real Three.js WebGL scenes, expose:

```js
window.__cloudrenderkitSetFrame = async (frame, timeSec, fps) => {
  // Update camera/mixer/uniforms deterministically to timeSec
  renderer.render(scene, camera);
};
```
