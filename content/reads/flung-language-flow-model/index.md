---
title: "Reading: FLUNG and Blockwise Language Generation"
date: 2026-12-05
description: "Black Forest Labs explains how FLUNG generates text by jointly denoising a block of token embeddings."
summary: "FLUNG can revise any of the 128 tokens in its current block. Its decoding traces show when the words settle and how many model evaluations could be saved by stopping there."
tags: [flow-matching, language-models, diffusion-models]
showtoc: false
ShowPostNavLinks: false
sourceTitle: "Towards Training Your Language Flow Model from Scratch"
sourceURL: "https://bfl.ai/research/flung"
sourceAuthors: [Black Forest Labs]
sourcePublication: "Black Forest Labs"
sourceDate: 2026-12-03
---

Black Forest Labs, December 3, 2026. [Towards Training Your Language Flow Model from Scratch](https://bfl.ai/research/flung)

## Summary

FLUNG starts a block of 128 tokens with Gaussian noise. On each denoising step, the model predicts a distribution over words and word pieces at every position. Averaging the token embeddings under those probabilities gives each position a direction to move. During training, cross-entropy rewards the probability assigned to the original token. During generation, every position can change until the block is committed and becomes context for the next one.

The article lets readers step through actual generations. Some blocks settle on the same tokens several steps before the sampler finishes. In the 32-step setting, committing a block after four consecutive steps with unchanged token predictions raised the reported average from four to 6.5 tokens per model evaluation. On GSM8K, accuracy moved from 89.1% to 88.5%.

## Why I’m keeping it

The decoding traces give me a way to think about early stopping in field generation. A token has an observable decision boundary. A continuous field needs a tolerance tied to the quantity I care about. I’d compare stopping when the field barely changes with stopping when a derived quantity, such as flux, settles.
