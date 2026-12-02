# Prerequisites

Before using RAG SDK, familiarize yourself with the following concepts and tools.

## Basic RAG Concepts

| Concept | Description | Learn More |
|:--|:--|:--|
| Retrieval-augmented generation (RAG) | Connects a large language model to an external knowledge base to improve answer accuracy and use up-to-date information. | [Wikipedia](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) |
| Embedding | Converts data such as text and images into vectors for similarity comparison and retrieval. | [Introduction](./01_introduction.md) |
| Vector database | Stores vectors and supports efficient similarity search. | [Databases](./api/databases.md) |
| Reranker | Reorders retrieved results to improve the relevance of the final results. | [Reranking](./api/reranker.md) |
| Knowledge base | A structured collection of data used to store and manage domain knowledge. | [Knowledge Management](./api/knowledge_management.md) |

## Hardware and Environment Requirements

- **Ascend NPU hardware**. Examples include the Atlas 300I Duo inference card, the Atlas 800I A2 inference server, and the Atlas 800I A3 supernode server. Familiarize yourself with installing and managing NPU driver and firmware versions. See [Firmware and Drivers](https://www.hiascend.com/hardware/firmware-drivers/community).
- **Operating system**. RAG SDK supports Linux distributions such as Ubuntu, openEuler, and KylinOS. Consult the [Installation Guide](./04_installation_guide.md) for deployment requirements.
- **Docker**. Container deployment is recommended. See the [Docker documentation](https://docs.docker.com/) for basic container operations.
- **CANN**. CANN provides the software stack for running workloads on Ascend AI processors. See the [CANN Installation Guide](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/900/softwareinst/instg/instg_0000.html).

## Related Technical Knowledge

| Topic | Recommended Knowledge | Resources |
|:--|:--|:--|
| Python | Basic syntax and package management with pip | [Python documentation](https://docs.python.org/3/) |
| Large language models | Basic LLM concepts and how to call model APIs | [Qwen3 documentation](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3-Dense.html) |
| Milvus | Vector database concepts and operations | [Milvus documentation](https://milvus.io/docs/overview.md) |
| LangChain | A framework for building RAG applications | [LangChain documentation](https://python.langchain.com/) |

## Next Steps

- [Quick Start](./03_quickstart.md) walks through deployment and running an example.
- [Installation Guide](./04_installation_guide.md) provides detailed installation instructions.
- [Development Process](./05_user_guide.md) explains how to build RAG applications with the SDK.
