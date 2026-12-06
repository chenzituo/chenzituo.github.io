---
title: "Reading: RL for Diffusion Models, Part 1"
date: 2026-12-05
description: "Andrei Filatov on how an image reward reaches the denoising steps that shaped the result."
summary: "A prompt asks for four cups and the model draws three. Filatov uses this example to explain which denoising decisions a reward can influence."
tags: [diffusion-models, reinforcement-learning, reward-optimization]
showtoc: false
ShowPostNavLinks: false
sourceTitle: "RL for Diffusion models: Part 1"
sourceURL: "https://anvilarth.github.io/rl-for-diffusion-part-1.html"
sourceAuthors: [Andrei Filatov]
sourcePublication: "Andrei Filatov’s blog"
sourceDate: 2026-10-26
---

Andrei Filatov, October 26, 2026. [RL for Diffusion models: Part 1](https://anvilarth.github.io/rl-for-diffusion-part-1.html)

## Summary

Filatov asks how a reward on a finished image can teach a diffusion model to draw the requested four cups. ReFL scores a clean-image estimate at one late denoising step. By then the cup count may already be settled. DRaFT-K scores the finished image and backpropagates through the last K sampling steps. The choice of K determines how far back the gradient reaches and how much of the trajectory training must retain.

A cup counter can also return just a number. Filatov explains how Flow-GRPO samples several trajectories for the same prompt and uses their relative rewards to reinforce the denoising choices associated with better counts.

## Why I’m keeping it

When choosing a reward for a generated field, I’d ask when the feature it measures takes shape. If large-scale structure settles early, a late-step update could smooth the field while leaving a misplaced front where it started.
