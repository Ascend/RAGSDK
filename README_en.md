<h1 align="center">RAG SDK</h1>

<div align="center">
<h2>Ascend Knowledge Retrieval Enhancement Development Kit for Large Language Models</h2>

[![Ascend](https://img.shields.io/badge/Community-RAGSDK-blue.svg)](https://www.hiascend.com/cn/developer/software/mindsdk)
[![License](https://badgen.net/badge/License/MulanPSL-2.0/blue)](./LICENSE.md)
[![Zread](https://img.shields.io/badge/Zread-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/Ascend/RAGSDK)
[![DeepWiki](https://img.shields.io/badge/DeepWiki-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==)](https://deepwiki.com/Ascend/RAGSDK)

</div>

## ✨ Latest Updates

🔹 **[2026.04.25]**: [RAG SDK 26.0.0 Release Version Released](https://gitcode.com/Ascend/RAGSDK/releases/v26.0.0)

🔹 **[2025.12.30]**: RAG SDK open-sourced

## ℹ️ Introduction

RAG SDK is an Ascend knowledge retrieval enhancement development kit for large language models. To address the issues of slow knowledge updates and weak question-answering capabilities in vertical domains, it provides capabilities such as multimodal document parsing, knowledge base management, domain-specific tuning, and generation enhancement. It helps users quickly build high-performance, highly accurate large language model question-answering systems on the Ascend platform, lowers the barrier to developing large language model applications, and supports integration with the open-source ecosystem.

<img src="./docs/en/figures/ragsdk_architecture.svg" width="1200"/>

## ⚙️ Features

RAG SDK provides the following core modules:

| Category | Module | Description |
|:--|:--|:--|
| Knowledge Management | Document Parsing and Splitting | Supports parsing, splitting, and management of various file types, including documents, tables, and images. |
| Vectorization | Embedding | Calls vectorization models to encode text into vectors. Supports local deployment and service-based deployment. |
| Retrieval | Retrieval | Based on the Ascend NPU heterogeneous retrieval acceleration framework, provides high-performance vector retrieval. |
| Ranking | Reranker | Performs fine-grained ranking of retrieval results to improve retrieval quality. |
| Cache | Cache | Supports exact-match cache and semantic-similarity cache to accelerate RAG applications. |
| Knowledge Graph | GraphRag | A structured, hierarchical retrieval-augmented generation (RAG) approach. |

For detailed features and usage guidance, see the corresponding sections in the [User Guide](./docs/en/05_user_guide.md).

## 🚀 Quick Start

RAG SDK provides a simple example to help you quickly experience the knowledge retrieval enhancement workflow using RAG SDK. For details, see [Quick Start](docs/en/03_quickstart.md).

## 📦 Installation Guide

RAG SDK can be installed in containers or on physical machines. For detailed installation and deployment instructions, see [Installation Guide](docs/en/04_installation_guide.md).

## 📘 User Guide

For the user guide of RAG SDK, see the complete documentation navigation: **[RAG SDK Developer Documentation](docs/en/_menu_ragsdk.md)**.

## 🛠️ Contribution Guide

You are welcome to contribute to the project. For contribution processes and specifications, see [Contribution Guide](CONTRIBUTING.md).

## ⚖️ Related Information

🔹 [Release Notes](docs/en/release_notes.md)<br>
🔹 [License Statement](./LICENSE.md)<br>
🔹 [Security Hardening](docs/en/07_security_hardening.md)<br>
🔹 [Disclaimer](docs/en/disclaimer.md)<br>

## 🤝 Suggestions and Communication

If you have any questions or ideas during use or participation, feel free to communicate with us, submit feedback, or join the community discussions through the following channels.

| Resource | Description |
|:--|:--|
| [FAQ](docs/en/08_faq.md) | Frequently asked questions and usage Q&A |
| [Create Issue](https://gitcode.com/Ascend/RAGSDK/issues/new) | Submit bugs, requests, or suggestions |
| [Community Tasks](https://gitcode.com/Ascend/RAGSDK/issues) | View and claim community tasks |
| [Meeting Calendar](https://meeting.ascend.osinfra.cn/?sig=sig-MindSeriesSDK) | Community regular meetings and event schedule |
