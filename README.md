# GPTCraft

A native C++ Android voxel sandbox prototype rendered with Vulkan.

## Current prototype

- Android NativeActivity; no Java/Kotlin gameplay code
- C++20, Android NDK and CMake
- Vulkan 1.0 swapchain, graphics pipeline, depth buffer and GLSL shaders
- Deterministic procedural terrain with an endless chunk-streaming world, colored grass, dirt, stone and snowy peaks
- First-person camera with independent multi-touch look controls
- Portrait-first left virtual joystick for movement
- Jump button, gravity and height-field/block-step collision
- Blue sky, crosshair and on-screen FPS counter
- Portrait Android UI with screen-size-aware controls
- GitHub Actions builds debug APKs for ARM64 and ARMv7

## Build APK

A push to `main`, a pull request, or manual workflow dispatch runs **Android APK**.

1. Open the repository's **Actions** tab.
2. Select the latest **Android APK** workflow run.
3. Download the `GPTCraft-debug-apk` artifact.
4. Extract the ZIP and install `app-debug.apk` on a Vulkan-capable Android device.

The APK is a debug build and can be installed directly. Android may ask you to allow installation from the app used to open it.

## Toolchain

- JDK 17
- Gradle 8.9
- Android Gradle Plugin 8.7.3
- Android SDK Platform 35 / Build Tools 35.0.0
- Android NDK 27.2.12479018
- CMake 3.22.1
- `glslangValidator` (GLSL to SPIR-V)

## Device requirements

Android 8.0+ (API 26+) and Vulkan 1.0 support. The manifest requires Vulkan. Actual compatibility and performance depend on the device's GPU and Android Vulkan driver.

## Known prototype limits

This is an early playable foundation, not a finished Minecraft clone. Terrain is generated from deterministic value noise and streamed as a moving 5 × 5 chunk window (16 × 16 blocks per chunk). The world can continue generating as the player travels; only nearby chunks are kept in the active mesh. Collision follows the generated height field rather than a complete arbitrary voxel collision grid. Block placing/mining, inventory, audio, and persistence are not implemented yet.
