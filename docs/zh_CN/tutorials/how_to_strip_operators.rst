如何进行编译期算子与内核裁剪
==============================

:link_to_translation:`en:[English]`

在默认构建配置下，ESP-DL 会注册全部算子模块，并链接目标芯片上全部算子内核。开启编译期算子与内核裁剪功能（``CONFIG_ESPDL_COMPILE_STRIP``）后，构建系统会在 CMake 配置阶段根据项目实际使用的模型或需求清单，仅生成所需算子的注册表与内核选择表，并在链接阶段通过 ``--gc-sections`` 自动剔除未引用的模块实现与汇编符号，从而显著减小固件 Flash 体积。

.. note::

   当前裁剪规格处于 ``0.1`` 预览阶段：

   - **模块级裁剪**\ （``dl_module_register.inc``）已覆盖全部算子模块。
   - **内核级精细裁剪**\ （``select/dl_<op>_select.inc`` 等表驱动内核选择表）已覆盖 ``Conv`` / ``Gemm`` / ``MatMul``\ （``conv`` 基础层）、16 个二元逐元素算子（``add``、``sub``、``mul``、``div``、``pow``、``mod``、``equal``、``greater``、``greater_or_equal``、``less``、``less_or_equal``、``and``、``or``、``xor``、``min``、``max`` 基础层）、10 个归约算子（``reduce_l1``、``reduce_l2``、``reduce_log_sum``、``reduce_log_sum_exp``、``reduce_max``、``reduce_mean``、``reduce_min``、``reduce_prod``、``reduce_sum``、``reduce_sum_square`` 基础层）、``LayerNormalization``\ （``layernorm``）、``LpNormalization``\ （``lpnorm``）与 ``RMSNormalization``\ （``rmsnorm``），后续将逐步扩展到更多算子。

.. contents::
   :local:
   :depth: 2

工作原理
--------

编译期裁剪采用 **两阶段声明式流水线**：

1. **声明阶段（各组件** ``CMakeLists.txt`` **）**：
   任意应用组件或模型组件在 ``idf_component_register()`` 之后引入 ``cmake/strip.cmake``，调用 ``esp_dl_strip_add(...)`` 声明未加密的 ``.espdl`` 模型或 ``.req.yml`` 需求清单（用于离线解析模型、加密模型或手写模块/基础层需求），函数按扩展名自动识别并支持混传。

2. **解析与收敛阶段（配置末尾自动执行** ``esp_dl_strip_finalize`` **）**：
   待整个工程所有组件的 ``CMakeLists.txt`` 执行完毕后，构建系统自动调用：

   - ``esp-dl/spec/resolve.py``：将所有 ``.espdl`` 模型解析为规范的 ``.req.yml`` 文件。
   - ``esp-dl/spec/merge.py``\ （由 ``esp-dl/spec/generate.py`` 调用）：对所有 ``.req.yml`` 做严格校验并取并集合并。
   - ``esp-dl/spec/generate.py``：在 ``esp-dl`` 构建目录（通常为 ``build/esp-idf/esp-dl/`` 或 ``build/esp-idf/espressif__esp-dl/``）下生成：

     - ``dl_compile_req.yml``：本次构建最终生效的合并需求清单（便于审计与排查）。
     - ``dl_module_register.inc``：仅包含所需算子的反序列化注册表。
     - ``select/dl_<op>_select.inc``\ （如 ``select/dl_conv_select.inc``、``select/dl_add_select.inc``、``select/dl_reduce_mean_select.inc``、``select/dl_layernorm_select.inc``、``select/dl_lpnorm_select.inc``、``select/dl_rmsnorm_select.inc`` 等）：仅包含所需基础层内核的查表项。

   在随后的链接阶段，未被引用的 C++ 算子与汇编内核会随各自的独立 section 被链接器自动回收。

.. note::

   当 ``CONFIG_ESPDL_COMPILE_STRIP=n``\ （默认关闭）时，构建系统会生成全量注册表与全量内核表，``CMakeLists.txt`` 中的 ``esp_dl_strip_add()`` 声明不会产生裁剪效果（配置阶段仍会校验声明的文件路径与扩展名），方便在同一份代码中随时切换全量构建与裁剪构建。

快速开始（基于 ``.espdl`` 模型自动裁剪）
----------------------------------------

对于大多数直接加载未加密 ``.espdl`` 模型推理的项目，只需三步即可完成自动裁剪。

1. **在 Kconfig 中开启编译期裁剪**

   运行 ``idf.py menuconfig``，启用以下选项：

   .. code-block:: text

      Component config --->
          ESP-DL --->
              [*] Enable compile-time operator and kernel stripping

   或者直接在项目的 ``sdkconfig.defaults`` 中添加：

   .. code-block:: ini

      CONFIG_ESPDL_COMPILE_STRIP=y

2. **在组件的** ``CMakeLists.txt`` **中声明模型依赖**

   在 ``idf_component_register()`` **之后** 引入 ``cmake/strip.cmake``，并调用 ``esp_dl_strip_add(...)``\ （支持一次传入一个或多个 ``.espdl`` / ``.req.yml`` 文件）：

   .. code-block:: cmake

      idf_component_register(
          SRCS "app_main.cpp"
          INCLUDE_DIRS "."
      )

      # 兼容 ESP Component Registry (espressif__esp-dl) 与本地组件 (esp-dl)
      idf_build_get_property(build_components BUILD_COMPONENTS)
      if("espressif__esp-dl" IN_LIST build_components)
          idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
      elseif("esp-dl" IN_LIST build_components)
          idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
      endif()

      include(${espdl_dir}/cmake/strip.cmake)
      esp_dl_strip_add("${CMAKE_CURRENT_LIST_DIR}/models/mobilenet_v2.espdl")

   如果工程包含多个模型（或分布在多个组件中），可以在各组件的 ``CMakeLists.txt`` 中分别调用 ``esp_dl_strip_add(...)``，构建系统会自动对所有声明取并集。

   .. note::

      所有声明的 ``.espdl``\ （以及 ``.req.yml``）都应与当前构建目标 ``IDF_TARGET`` 匹配：若 ``.espdl`` 包含目标元数据且与 ``IDF_TARGET`` 不匹配（或 ``.req.yml`` 未包含 ``IDF_TARGET``），配置阶段 ``spec/resolve.py`` 或 ``spec/generate.py`` 会直接报错退出；若旧版 ``.espdl`` 不含目标元数据，配置阶段会输出 ``WARNING`` 并跳过目标兼容性检查。如果工程同时存放多个芯片平台的模型，请在 ``CMakeLists.txt`` 中按 ``IDF_TARGET`` 条件注册：

      .. code-block:: cmake

         idf_build_get_property(target IDF_TARGET)
         if(target STREQUAL "esp32p4" OR target STREQUAL "esp32s31")
             esp_dl_strip_add("${CMAKE_CURRENT_LIST_DIR}/models/model_p4.espdl")
         elseif(target STREQUAL "esp32s3")
             esp_dl_strip_add("${CMAKE_CURRENT_LIST_DIR}/models/model_s3.espdl")
         else()
             esp_dl_strip_add("${CMAKE_CURRENT_LIST_DIR}/models/model_c.espdl")
         endif()

3. **构建并确认裁剪结果**

   正常执行构建命令：

   .. code-block:: bash

      idf.py set-target esp32p4
      idf.py build

   构建完成后，可查看以下文件确认生效的算子与内核清单：

   - ``build/esp-idf/esp-dl/dl_compile_req.yml``\ （或 ``build/esp-idf/espressif__esp-dl/dl_compile_req.yml``）
   - 通过 ``idf.py size`` 或 ``idf.py size-components`` 对比开启裁剪前后的 Flash 占用。

进阶用法
--------

当项目使用加密模型、外部存储模型，或需要手动指定算子模块（``modules``）与基础层（``bases``）依赖时，统一通过 ``.req.yml`` 文件声明，并在 ``CMakeLists.txt`` 中通过 ``esp_dl_strip_add(...)`` 引入。``.espdl`` 与 ``.req.yml`` 可在同一工程甚至同一次调用中自由混用并自动合并。

使用 ``spec/resolve.py`` 离线生成 ``.req.yml``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

以下场景适合先离线解析出 ``.req.yml``，再提交到仓库或随组件分发：

- ``.espdl`` 模型使用 AES-128 加密（CMake 构建阶段不传递明文密钥）。
- 模型保存在外部存储（如 SD 卡、独立分区、OTA 下发），不在代码仓库内。
- 希望将模型依赖清单作为文本文件纳入版本控制，方便 Code Review。

``esp-dl/spec/resolve.py`` 专注将 ``.espdl`` 模型解析为规范的 ``.req.yml``：

.. code-block:: bash

   # 1. 从未加密 .espdl 自动推断支持的所有芯片目标并生成 .req.yml
   python3 esp-dl/spec/resolve.py \
       --espdl model_a.espdl model_b.espdl \
       -o my_models.req.yml

   # 2. 从 AES-128 加密的 .espdl 生成（--key 支持 .key 文件、32 位 hex 或 "0x01, 0x02, ..."）
   python3 esp-dl/spec/resolve.py \
       --espdl encrypted_model.espdl \
       --key path/to/aes.key \
       -o encrypted_model.req.yml

   # 3. 仅针对指定芯片生成（逗号分隔可指定多芯片）
   python3 esp-dl/spec/resolve.py \
       --espdl model_a.espdl \
       --target esp32p4,esp32s31 \
       -o p4_model.req.yml

然后在 ``CMakeLists.txt`` 中引入生成的 ``.req.yml``：

.. code-block:: cmake

   include(${espdl_dir}/cmake/strip.cmake)
   esp_dl_strip_add("${CMAKE_CURRENT_LIST_DIR}/my_models.req.yml")

使用 ``spec/merge.py`` 离线合并多份 ``.req.yml``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

当多个加密模型各自使用不同的 AES 密钥分别解析出 ``.req.yml``，或希望将模型清单与手写算子清单离线合并为单份规范文件分发时，可使用 ``esp-dl/spec/merge.py``：

.. code-block:: bash

   # 1. 合并多份 .req.yml（默认取所有文件共同支持的芯片交集并按 ISA 组聚合）
   python3 esp-dl/spec/merge.py \
       model_a.req.yml model_b.req.yml custom_ops.req.yml \
       -o merged.req.yml

   # 2. 仅针对指定芯片（或芯片列表）筛选并合并
   python3 esp-dl/spec/merge.py \
       model_a.req.yml custom_ops.req.yml \
       --target esp32p4 \
       -o merged_p4.req.yml

手写 ``.req.yml`` 声明模块与基础层
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

当代码直接手动构造 C++ 算子（例如 ``dl::module::Conv``、``dl::module::Softmax``）或直接调用基础层接口（例如 ``dl::base::Conv``）而没有对应 ``.espdl`` 模型时，可直接编写一份 ``.req.yml`` 并通过 ``esp_dl_strip_add(...)`` 引入：

.. code-block:: yaml

   spec_version: "0.1"
   targets:
     esp32p4, esp32s31:
       modules:
         # 省略 kernels 表示保留全部合法内核（Relu 无表驱动内核）
         Relu:
           register: true
         # 注册 Conv 并保留全部合法 Conv 内核
         Conv:
           register: true
           kernels: all
         # 仅保留指定 1x1 内核，不向 ModuleCreator 注册 Gemm 反序列化入口
         Gemm:
           register: false
           kernels:
             - dl_esp32p4_s8_conv_1x1
       bases:
         # 仅保留 conv 基础层指定内核，不注册任何 Module
         conv:
           - dl_esp32p4_s16_conv_3x3

如果仅需保留全部合法内核且均启用注册，也可使用更简洁的手写列表格式：

.. code-block:: yaml

   spec_version: "0.1"
   targets:
     esp32s3:
       modules:
         - Conv
         - Relu
         - Reshape
       bases:
         conv: all

``.req.yml`` 文件格式参考
-------------------------

规范示例
^^^^^^^^

``spec/resolve.py`` 与 ``spec/merge.py`` 输出的规范 ``.req.yml`` 会按芯片 ISA 编译组聚合目标（例如 ``esp32p4`` 与 ``esp32s31`` 共享完全一致的内核规则与汇编符号）：

.. code-block:: yaml

   spec_version: "0.1"
   targets:
     esp32p4, esp32s31:
       modules:
         Conv:
           register: true
           kernels:
             - dl_esp32p4_s8_conv_1x1_bias_relu
             - dl_esp32p4_s8_dwconv_3x3_pad_bias_relu
         MatMul:
           register: true
           kernels: []
         Relu:
           register: true
           kernels: []
       bases:
         conv:
           - dl_esp32p4_s16_conv_1x1

5 组 ISA 编译组
^^^^^^^^^^^^^^^

ESP-DL 按物理指令集能力将当前支持的 9 款芯片划分为 **5 组 ISA 编译组**。**同一编译组内的芯片共享一致的指令集扩展、内核源码、内核符号名与选核规则**，因此在 ``.req.yml`` 的 ``targets`` 下可以用逗号合并为一个键，共享同一份模块与内核清单：

.. list-table::
   :header-rows: 1
   :widths: 28 24 26 22

   * - 编译组（``targets`` 键）
     - 架构与指令集
     - 使用的内核符号前缀
     - 对应 ``esp-ppq`` 模型目标
   * - ``esp32``
     - Xtensa LX6 + MAC16
     - ``dl_xtensa_mac16_*`` + ``dl_xtensa_*`` + ``dl_c_*``
     - ``c``
   * - ``esp32s2``
     - Xtensa LX7（无 MAC16）
     - ``dl_xtensa_*`` + ``dl_c_*``
     - ``c``
   * - ``esp32c2, esp32c3, esp32c5, esp32c6``
     - RISC-V 标量（无 PIE）
     - ``dl_riscv_*`` + ``dl_c_*``
     - ``c``
   * - ``esp32s3``
     - Xtensa PIE V1 (TIE728)
     - ``dl_tie728_*`` + ``dl_c_*``
     - ``esp32s3``
   * - ``esp32p4, esp32s31``
     - RISC-V PIE V2
     - ``dl_esp32p4_*`` + ``dl_c_*``
     - ``esp32p4`` / ``esp32s31``

.. note::

   - **为何模型导出为 3 组，而编译组为 5 组？**
     在 ``esp-ppq`` 量化导出 ``.espdl`` 时，决定模型二进制内容的只有舍入模式与权重排布，所有非 PIE 芯片共享同一份 ``target="c"`` 模型。但在 ESP-DL 编译链接阶段，``esp32``\ （Xtensa + MAC16）、``esp32s2``\ （Xtensa 无 MAC16）与 RISC-V 标量芯片（``esp32c2`` / ``esp32c3`` / ``esp32c5`` / ``esp32c6``）具有不同的物理指令集与标量优化内核，因此 ``spec/resolve.py`` 解析 ``target="c"`` 模型时，会按这 3 个标量编译组分别输出对应的内核清单，保证未来指令集扩展演进时向后兼容。
   - **手写** ``.req.yml`` **时的分组与前缀说明**：
     上表“使用的内核符号前缀”列给出的是各编译组对应的 ISA 级符号族，具体算子仅提供其中已实现的子集（例如 ``conv`` 当前在 ``esp32`` 上使用 ``dl_xtensa_mac16_*`` 与 ``dl_c_*``，在 ``esp32s3`` 上仅使用 ``dl_tie728_*``，在 ``esp32p4`` / ``esp32s31`` 上仅使用 ``dl_esp32p4_*``）。建议优先通过 ``spec/resolve.py`` 生成清单，以确保每个内核名均对目标芯片合法。若手写具体内核符号名（如 ``dl_esp32p4_*`` 或 ``dl_xtensa_mac16_*``），请仅在同一编译组内合并芯片键，不同编译组需分开编写；若只声明算子模块并采用 ``kernels: all``\ （或省略 ``kernels``），则可以自由逗号组合多个芯片，构建期会自动展开为当前目标芯片的合法内核集合。

字段语义与校验规则
^^^^^^^^^^^^^^^^^^

``spec/merge.py``\ （以及构建期的 ``spec/generate.py``）在解析与合并 ``.req.yml`` 时遵循以下严格规则：

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - 字段 / 写法
     - 语义与校验规则
   * - ``spec_version``
     - **必填**。例如 ``"0.1"``。用于校验需求文件与当前 ESP-DL 规格版本是否兼容：``0.x`` 预览阶段要求主/次版本匹配；``1.x`` 稳定阶段要求主版本一致且需求文件次版本不高于工具链版本。
   * - ``targets``
     - 显式芯片目标映射，键必须为明确的芯片名或逗号分隔的多芯片名（如 ``esp32p4, esp32s31``），**不支持** ``all`` 通配键。具体分组关系参见上文“5 组 ISA 编译组”。
   * - ``modules.<Op>.register``
     - 布尔值（``true`` / ``false``），省略时默认 ``true``。合并多份 ``.req.yml`` 时按逻辑或（``OR``）聚合：只要任一来源要求注册，该模块即被注册。传入非布尔类型（例如字符串 ``"false"``）将直接报错。
   * - ``modules.<Op>.kernels``
     - - **省略** / ``all`` / ``null``：展开为该模块在目标芯片上的 **全部合法内核**。
       - **显式空列表** ``[]``：表示该模块需要 **0 个表驱动内核**\ （例如无表驱动内核的 ``Relu``，或使用 ``native_kn`` 原生路径的 S8/S16 ``MatMul``）。
       - **内核名列表**：仅保留所列内核；若出现当前芯片不支持或拼写错误的内核名，配置期立即报错。
   * - 未知键校验
     - 模块条目中仅允许出现 ``register`` 与 ``kernels`` 两个键，任何拼错或未知键都会在配置阶段直接报错退出，防止静默退化为全量表。
   * - ``bases.<base>``
     - 直接向指定基础层（当前支持 ``conv``、``add`` / ``sub`` / ``mul`` / ``div`` / ``pow`` / ``mod`` / ``equal`` / ``greater`` / ``greater_or_equal`` / ``less`` / ``less_or_equal`` / ``and`` / ``or`` / ``xor`` / ``min`` / ``max``、``reduce_l1`` / ``reduce_l2`` / ``reduce_log_sum`` / ``reduce_log_sum_exp`` / ``reduce_max`` / ``reduce_mean`` / ``reduce_min`` / ``reduce_prod`` / ``reduce_sum`` / ``reduce_sum_square``、``layernorm``、``lpnorm``、``rmsnorm``）追加内核列表（支持 ``all``、``null``、``[]`` 或具体内核名列表），不注册任何 ``Module``。

CMake API 速查表
----------------

接口定义在 ``${espdl_dir}/cmake/strip.cmake`` 中，必须在 ``idf_component_register()`` 之后调用：

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - CMake 函数
     - 说明
   * - ``esp_dl_strip_add(<f1> [f2 ...])``
     - 注册一个或多个未加密 ``.espdl`` 模型和/或 ``.req.yml``\ （``.yaml``）需求文件；函数按文件扩展名自动分流并在构建期合并。

常见问题与排查
--------------

1. **开启** ``CONFIG_ESPDL_COMPILE_STRIP=y`` **后配置报错：** ``no esp_dl_strip_add() declarations were registered``

   - **原因**：已开启裁剪开关，但整个工程中没有任何组件调用 ``esp_dl_strip_add()``。
   - **解决**：在应用或模型组件的 ``CMakeLists.txt`` 中引入 ``cmake/strip.cmake`` 并添加 ``esp_dl_strip_add(...)`` 声明；如果暂时不需要裁剪，请将 ``CONFIG_ESPDL_COMPILE_STRIP`` 设为 ``n``。

2. **运行时报错** ``Do not support <Op>, please implement and register it first.``

   - **原因**：模型反序列化遇到了某个算子，但该算子未在最终生成的 ``dl_module_register.inc`` 中注册。
   - **排查**：检查 ``build/esp-idf/<esp-dl>/dl_compile_req.yml``，确认是否遗漏了某个 ``.espdl`` 模型文件，或在手写 ``.req.yml`` 时将该算子的 ``register`` 设为了 ``false``。

3. **运行时报错** ``no <Op> kernel for packed key 0x....``（如 ``Conv``、``Add``、``Reduce``、``LayerNorm``、``LpNorm``、``RMSNorm``）

   - **原因**：执行表驱动算子时命中了未被包含在对应 ``select/dl_<op>_select.inc`` 中的内核键。
   - **排查**：

     - 若通过 ``dl::base::*`` 或手写 C++ ``dl::module::*`` 直接推理（未提供对应 ``.espdl``），需在 ``.req.yml`` 中补充对应的 ``bases.<base>`` 或 ``modules.<Op>`` 声明并通过 ``esp_dl_strip_add(...)`` 引入。
     - 若运行时通过 ``Model(..., input_shapes)`` 覆盖输入形状并改变了对齐或广播模式，需在 ``.req.yml`` 中显式补充额外内核（或设置 ``bases.<base>: all`` 以保留该 Base 的全量内核），因为编译裁剪仅保留 ``.espdl`` 静态形状所需的内核。
     - Elementwise 与 Reduce 编译裁剪默认模型张量均满足 16 字节指针自然对齐（参数由 FlatBuffers ``force_align: 16`` 保证，激活缓冲区由 ``MemoryManager`` 按 16 字节对齐分配）。若业务代码向裁剪后的固件传入未按 16 字节对齐的自定义缓冲区，运行时会回落到 ``_unaligned`` 内核键（``c_align=0``），需在 ``.req.yml`` 中显式补充该内核（或设置 ``bases.<base>: all``）。
     - 若模型被替换或重新量化导出，需重新运行 ``idf.py build``\ （直接引用 ``.espdl`` 时 CMake 会自动触发重新配置；若引用离线 ``.req.yml``，需重新执行 ``spec/resolve.py`` 并按需执行 ``spec/merge.py`` 更新清单）。

4. **生成的** ``.req.yml`` **中** ``MatMul`` **或普通算子的** ``kernels`` **为** ``[]`` **，这是错误吗？**

   - **不是错误**。以下三种情况都会精确生成 ``kernels: []``：

     - 算子本身没有表驱动内核选择表（如 ``Relu``、``Softmax``、``Reshape`` 等）。
     - 模型中的 S8/S16 ``MatMul`` 仅使用 ``input1_layout=native_kn`` 原生路径，不经过量化 Conv 1x1 内核查表，因此不需要拉入任何 Conv 内核。
     - 单输入的变参 ``Min`` 或 ``Max`` 节点在 ``forward`` 中仅通过 ``TensorBase::assign`` 复制输入，不调用任何 elementwise 内核。

5. **解析旧版** ``.espdl`` **时看到** ``WARNING: ... model has no 'targets'/'target' metadata``

   - 旧版导出的 ``.espdl`` 可能未写入芯片目标元数据。该警告仅跳过“模型是否支持当前芯片”的静态检查，不影响算子与内核提取。建议后续使用新版 ``esp-ppq`` 重新导出模型，或在离线调用 ``spec/resolve.py`` 时显式传入 ``--target``。
