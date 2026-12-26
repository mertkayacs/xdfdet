# Changelog

## [1.2.0](https://github.com/mertkayacs/xdfdet/compare/v1.1.2...v1.2.0) (2026-12-26)


### Features

* **cli:** add a root --version option ([#88](https://github.com/mertkayacs/xdfdet/issues/88)) ([eb1081a](https://github.com/mertkayacs/xdfdet/commit/eb1081a7f3c7a059a13e835551db12af2e4f2e54))
* **cli:** save video predictions with --out ([#61](https://github.com/mertkayacs/xdfdet/issues/61)) ([d3151cf](https://github.com/mertkayacs/xdfdet/commit/d3151cf472300d5dc81a990060aafec25297ad0c))
* **cli:** support CSV output for evaluation metrics ([#63](https://github.com/mertkayacs/xdfdet/issues/63)) ([f26c6b8](https://github.com/mertkayacs/xdfdet/commit/f26c6b8c790421ec9eed6dbce3f767bb563dc4fc))
* **crop:** add a --frames option ([#60](https://github.com/mertkayacs/xdfdet/issues/60)) ([d6ab10e](https://github.com/mertkayacs/xdfdet/commit/d6ab10eccb84a53722affcc558c9066d7e22e911))
* **crop:** print how many videos were written, present or failed ([#59](https://github.com/mertkayacs/xdfdet/issues/59)) ([f6520e8](https://github.com/mertkayacs/xdfdet/commit/f6520e8e031e14a00dce628ea194fe7db5f37e8a))


### Bug Fixes

* **cli:** create the training output directory before fitting ([#69](https://github.com/mertkayacs/xdfdet/issues/69)) ([352619b](https://github.com/mertkayacs/xdfdet/commit/352619b00b1941628f567212b2c7bb50986e9852))
* **cli:** discover all supported video extensions when cropping ([#62](https://github.com/mertkayacs/xdfdet/issues/62)) ([c13a274](https://github.com/mertkayacs/xdfdet/commit/c13a27418c5e6632c884aab6f57d70539f3393aa))
* **data:** pair all supported cropped video extensions ([#72](https://github.com/mertkayacs/xdfdet/issues/72)) ([661dbea](https://github.com/mertkayacs/xdfdet/commit/661dbea64809753aa6f7eee760e6c151cd880a65))
* **dataset:** keep final partial batch in PairSequence ([#73](https://github.com/mertkayacs/xdfdet/issues/73)) ([7ab5673](https://github.com/mertkayacs/xdfdet/commit/7ab56735df76d97b5ee0e38ef82bce179551f721))
* **model:** report malformed checkpoint archives ([#76](https://github.com/mertkayacs/xdfdet/issues/76)) ([89c0cfc](https://github.com/mertkayacs/xdfdet/commit/89c0cfc3a7e9d03d51782b930a3f0f29421c9220))


### Documentation

* **contributing:** welcome big pull requests ([96a8f78](https://github.com/mertkayacs/xdfdet/commit/96a8f78ee91373704ce1e21fe094a6ca691f8af1))
* **readme:** correct stale version and test guidance ([#68](https://github.com/mertkayacs/xdfdet/issues/68)) ([1ce2351](https://github.com/mertkayacs/xdfdet/commit/1ce2351bd2204213f9ee41cc8ad49ce7a5b90a45))

## [1.1.2](https://github.com/mertkayacs/xdfdet/compare/v1.1.1...v1.1.2) (2026-12-19)


### Bug Fixes

* **landmarks:** retry predictor download when it is not bz2 ([#48](https://github.com/mertkayacs/xdfdet/issues/48)) ([f42ecc6](https://github.com/mertkayacs/xdfdet/commit/f42ecc62530b5c1f6611c4f9290cf72ecc93c92c))

## [1.1.1](https://github.com/mertkayacs/xdfdet/compare/v1.1.0...v1.1.1) (2026-12-19)


### Bug Fixes

* **model:** report missing model files cleanly ([#44](https://github.com/mertkayacs/xdfdet/issues/44)) ([cb8d853](https://github.com/mertkayacs/xdfdet/commit/cb8d853bd16250755570b63c8f89fcde33e12b96))


### Documentation

* **readme:** add a live downloads badge from the reach-totals feed ([#42](https://github.com/mertkayacs/xdfdet/issues/42)) ([ceead53](https://github.com/mertkayacs/xdfdet/commit/ceead531e1845a3398f7b7a8ee0743f2e15b7977))
* **readme:** add sponsorship section ([e6aad4c](https://github.com/mertkayacs/xdfdet/commit/e6aad4ca33d928d4f3bf0e5aab52a471210afce5))
* **readme:** describe the lab as an international lab based in Türkiye ([8700be3](https://github.com/mertkayacs/xdfdet/commit/8700be3ee3ea55ec54b0428a7b4f77a3b45cd642))
* **readme:** link the downloads badge to its platform ([#43](https://github.com/mertkayacs/xdfdet/issues/43)) ([d33e228](https://github.com/mertkayacs/xdfdet/commit/d33e228995cce44e183fa0c07c2617b2aed51f2a))
* **readme:** say the lab is based in Türkiye ([64eaf95](https://github.com/mertkayacs/xdfdet/commit/64eaf954a2156f8cda6a057123894fa46d342cea))
* **readme:** shorten sponsorship note ([2a2638f](https://github.com/mertkayacs/xdfdet/commit/2a2638f8e50b9c93617a13213cac7080409e6acf))

## [1.1.0](https://github.com/mertkayacs/xdfdet/compare/v1.0.2...v1.1.0) (2026-12-13)


### Features

* **cli:** score multiple videos with a shared model ([#37](https://github.com/mertkayacs/xdfdet/issues/37)) ([62e39c5](https://github.com/mertkayacs/xdfdet/commit/62e39c5ff28934a3bb21b484a4a467a5a795b5d2))


### Bug Fixes

* **cli:** create parent directories for analyze output ([#38](https://github.com/mertkayacs/xdfdet/issues/38)) ([22c645e](https://github.com/mertkayacs/xdfdet/commit/22c645ef49f36f78720bf194867874bf6a0dac04))
* **cli:** explain a missing or empty --data folder ([#22](https://github.com/mertkayacs/xdfdet/issues/22)) ([769fefc](https://github.com/mertkayacs/xdfdet/commit/769fefc807e569cf3d4bb978714717a4fcaba9f4)), closes [#17](https://github.com/mertkayacs/xdfdet/issues/17)
* **predict:** create the --gradcam folder and fail when the overlay is not written ([#21](https://github.com/mertkayacs/xdfdet/issues/21)) ([ad79058](https://github.com/mertkayacs/xdfdet/commit/ad790589b9c5544e97366737fda425622f1bd40d))
* **predict:** report missing or unreadable video instead of face error ([#20](https://github.com/mertkayacs/xdfdet/issues/20)) ([f0fedd0](https://github.com/mertkayacs/xdfdet/commit/f0fedd0d801404851eabce327e12fd3feb856082))
* **video:** report output writer open failures ([#30](https://github.com/mertkayacs/xdfdet/issues/30)) ([4eb8e76](https://github.com/mertkayacs/xdfdet/commit/4eb8e7629612d562b8aea6bf13a4e42704331119))


### Documentation

* **contributing:** explain how to claim an issue ([#34](https://github.com/mertkayacs/xdfdet/issues/34)) ([d8e631f](https://github.com/mertkayacs/xdfdet/commit/d8e631f12591f7c7aba362b447735f23a61b483d))
* **readme:** use sharp media ([8303cbc](https://github.com/mertkayacs/xdfdet/commit/8303cbc26fb89b90c8b9289541a3f771f0ec8dc5))
