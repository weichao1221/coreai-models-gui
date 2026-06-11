// Copyright 2026 Apple Inc.
//
// Use of this source code is governed by a BSD-3-clause license that can
// be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

import AppKit
import Combine
import SwiftUI

@main
struct CoreAIModelsGUIApp: App {
    @StateObject private var model = AppModel()

    init() {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate(ignoringOtherApps: true)
    }

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 1080, minHeight: 720)
        }
        .windowStyle(.titleBar)
        .commands {
            CommandGroup(replacing: .newItem) {}
        }
    }
}

enum ModelSource: String, CaseIterable, Identifiable {
    case huggingface
    case modelscope

    var id: String { rawValue }

    var title: String {
        switch self {
        case .huggingface: "HuggingFace"
        case .modelscope: "魔搭社区 ModelScope"
        }
    }
}

enum ExportType: String, CaseIterable, Identifiable {
    case llm
    case diffusion
    case utility

    var id: String { rawValue }
    var title: String {
        switch self {
        case .llm: "LLM"
        case .diffusion: "Diffusion"
        case .utility: "独立脚本"
        }
    }
}

enum TargetPlatform: String, CaseIterable, Identifiable {
    case macOS
    case iOS

    var id: String { rawValue }
}

enum RuntimeTool: String, CaseIterable, Identifiable {
    case llmRunner
    case llmBenchmark
    case diffusionRunner
    case imageSegmenter
    case objectDetector

    var id: String { rawValue }

    var title: String {
        switch self {
        case .llmRunner: "LLM 运行"
        case .llmBenchmark: "LLM Benchmark"
        case .diffusionRunner: "Diffusion 运行"
        case .imageSegmenter: "图像分割"
        case .objectDetector: "目标检测"
        }
    }

    var executableName: String {
        switch self {
        case .llmRunner: "llm-runner"
        case .llmBenchmark: "llm-benchmark"
        case .diffusionRunner: "diffusion-runner"
        case .imageSegmenter: "image-segmenter"
        case .objectDetector: "object-detector"
        }
    }
}

struct DependencyCheck: Identifiable {
    let id = UUID()
    let name: String
    let command: [String]
    let installCommand: [String]?
    var status: CheckStatus = .pending
    var detail: String = ""

    var commandText: String {
        command.joined(separator: " ")
    }

    var installText: String? {
        installCommand?.joined(separator: " ")
    }
}

enum CheckStatus {
    case pending
    case checking
    case ok
    case missing
    case failed

    var title: String {
        switch self {
        case .pending: "未检查"
        case .checking: "检查中"
        case .ok: "已安装"
        case .missing: "缺失"
        case .failed: "异常"
        }
    }

    var color: Color {
        switch self {
        case .pending: .secondary
        case .checking: .blue
        case .ok: .green
        case .missing: .orange
        case .failed: .red
        }
    }
}

struct ModelEntry: Identifiable, Hashable, Decodable {
    let type: String?
    let shortName: String
    let family: String?
    let variant: String?
    let hfId: String
    let compression: String?
    let computePrecision: String?
    let maxContextLength: Int?
    let modelType: String?
    let task: String?
    let exportScript: String?
    let platforms: [String]?

    var id: String {
        [type, shortName, variant].compactMap { $0 }.joined(separator: ":")
    }

    var displayTitle: String {
        if let variant, !variant.isEmpty {
            return "\(shortName) · \(variant)"
        }
        return shortName
    }

    enum CodingKeys: String, CodingKey {
        case type
        case shortName = "short_name"
        case family
        case variant
        case hfId = "hf_id"
        case compression
        case computePrecision = "compute_precision"
        case maxContextLength = "max_context_length"
        case modelType = "model_type"
        case task
        case exportScript = "export_script"
        case platforms
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var repoPath: String = findDefaultRepoPath()
    @Published var source: ModelSource = .huggingface
    @Published var exportType: ExportType = .llm
    @Published var platform: TargetPlatform = .macOS
    @Published var models: [ModelEntry] = []
    @Published var selectedModelID: ModelEntry.ID?
    @Published var outputDir: String = "\(findDefaultRepoPath())/exports"
    @Published var compression: String = ""
    @Published var computePrecision: String = ""
    @Published var maxContextLength: String = ""
    @Published var components: String = ""
    @Published var utilityExtraArgs: String = ""
    @Published var dynamicShapes: Bool = false
    @Published var localFilesOnly: Bool = true
    @Published var overwrite: Bool = false
    @Published var dryRun: Bool = false
    @Published var runtimeTool: RuntimeTool = .llmRunner
    @Published var runtimeModelPath: String = ""
    @Published var runtimePrompt: String = "Hello"
    @Published var runtimeImagePath: String = ""
    @Published var runtimePoint: String = "100,100"
    @Published var dependencies: [DependencyCheck] = AppModel.defaultDependencies()
    @Published var isRunning = false
    @Published var logText = ""

    var selectedModel: ModelEntry? {
        models.first { $0.id == selectedModelID }
    }

    var exportCommand: [String] {
        guard let model = selectedModel else { return [] }
        var args = ["uv", "run"]
        switch exportType {
        case .llm:
            args.append("coreai.llm.export")
        case .diffusion:
            args.append("coreai.diffusion.export")
        case .utility:
            args.append("coreai.utility.export")
        }
        args.append(model.shortName)
        if exportType == .llm {
            args.append(contentsOf: ["--platform", platform.rawValue])
            appendOption("--max-context-length", maxContextLength, to: &args)
        } else if exportType == .diffusion {
            args.append(contentsOf: ["--platform", platform.rawValue])
        }
        appendOption("--output-dir", outputDir, to: &args)
        if exportType != .utility {
            appendOption("--compression", compression, to: &args)
        }
        if exportType == .utility {
            appendOption("--dtype", computePrecision, to: &args)
        } else {
            appendOption("--compute-precision", computePrecision, to: &args)
        }
        if exportType == .diffusion {
            let selectedComponents = components.split(separator: " ").map(String.init)
            if !selectedComponents.isEmpty {
                args.append("--components")
                args.append(contentsOf: selectedComponents)
            }
        }
        args.append(contentsOf: ["--model-source", source.rawValue])
        if localFilesOnly {
            args.append("--local-files-only")
        }
        if overwrite {
            args.append("--overwrite")
        }
        if exportType == .utility {
            if dynamicShapes {
                args.append("--dynamic")
            }
            let extraArgs = splitCommandLine(utilityExtraArgs)
            if !extraArgs.isEmpty {
                args.append("--extra-args")
                args.append(contentsOf: extraArgs)
            }
        }
        if dryRun && exportType != .utility {
            args.append("--dry-run")
        }
        return args
    }

    var downloadCommand: [String] {
        guard let model = selectedModel else { return [] }
        var args = [
            "uv", "run", "coreai.model.download",
            model.shortName,
            "--type", exportType.rawValue,
            "--source", source.rawValue,
            "--json",
        ]
        if exportType == .llm {
            args.append(contentsOf: ["--platform", platform.rawValue])
        }
        if localFilesOnly {
            args.append("--local-files-only")
        }
        return args
    }

    var runtimeCommand: [String] {
        var args = ["swift", "run", "-c", "release", runtimeTool.executableName]
        appendOption("--model", runtimeModelPath, to: &args)
        switch runtimeTool {
        case .llmRunner:
            appendOption("--prompt", runtimePrompt, to: &args)
        case .llmBenchmark:
            break
        case .diffusionRunner:
            appendOption("--prompt", runtimePrompt, to: &args)
        case .imageSegmenter:
            appendOption("--image", runtimeImagePath, to: &args)
            appendOption("--prompt", runtimePrompt, to: &args)
            appendOption("--point", runtimePoint, to: &args)
        case .objectDetector:
            appendOption("--image", runtimeImagePath, to: &args)
        }
        return args
    }

    static func defaultDependencies() -> [DependencyCheck] {
        [
            DependencyCheck(
                name: "uv",
                command: ["/usr/bin/env", "uv", "--version"],
                installCommand: ["/usr/bin/env", "brew", "install", "uv"]
            ),
            DependencyCheck(
                name: "Xcode 命令行工具",
                command: ["/usr/bin/xcodebuild", "-version"],
                installCommand: ["/usr/bin/xcode-select", "--install"]
            ),
            DependencyCheck(
                name: "Core AI 编译工具",
                command: ["/usr/bin/xcrun", "--find", "coreai-build"],
                installCommand: nil
            ),
            DependencyCheck(
                name: "HuggingFace CLI",
                command: ["/usr/bin/env", "hf", "--version"],
                installCommand: ["/usr/bin/env", "brew", "install", "hf"]
            ),
            DependencyCheck(
                name: "ModelScope Python 包",
                command: ["/usr/bin/env", "uv", "run", "python", "-c", "import modelscope; print(modelscope.__version__)"],
                installCommand: ["/usr/bin/env", "uv", "pip", "install", "modelscope"]
            ),
        ]
    }

    func refreshModels() {
        runTask(title: "刷新模型列表") { [self] in
            let args = [
                "uv", "run", "coreai.model.registry",
                "--list-models", "--type", self.exportType.rawValue, "--json",
            ]
            let result = try await Shell.run(args, currentDirectory: self.repoPath)
            let decoded = try JSONDecoder().decode([ModelEntry].self, from: Data(result.stdout.utf8))
            await MainActor.run {
                self.models = decoded.filter { entry in
                    if self.exportType == .llm {
                        return entry.variant == self.platform.rawValue
                    }
            if self.exportType == .utility {
                return entry.platforms?.contains(self.platform.rawValue) ?? true
            }
                    return true
                }
                self.selectedModelID = self.models.first?.id
                self.applySelectedModelDefaults()
                self.appendLog(result.combinedOutput)
            }
        }
    }

    func checkDependencies() {
        for index in dependencies.indices {
            dependencies[index].status = .checking
            dependencies[index].detail = ""
        }
        for index in dependencies.indices {
            Task {
                let check = dependencies[index]
                do {
                    let result = try await Shell.run(check.command, currentDirectory: repoPath)
                    await MainActor.run {
                        dependencies[index].status = result.exitCode == 0 ? .ok : .missing
                        dependencies[index].detail = firstLine(result.combinedOutput)
                    }
                } catch {
                    await MainActor.run {
                        dependencies[index].status = .failed
                        dependencies[index].detail = error.localizedDescription
                    }
                }
            }
        }
    }

    func installDependency(_ dependency: DependencyCheck) {
        guard let command = dependency.installCommand else { return }
        runTask(title: "安装 \(dependency.name)") { [self] in
            let result = try await Shell.run(command, currentDirectory: self.repoPath, stream: self.appendLog)
            await MainActor.run {
                self.appendLog(result.combinedOutput)
                self.checkDependencies()
            }
        }
    }

    func checkOrDownloadModel() {
        runTask(title: localFilesOnly ? "检查本地模型" : "下载模型") { [self] in
            let result = try await Shell.run(
                self.downloadCommand,
                currentDirectory: self.repoPath,
                stream: self.appendLog
            )
            await MainActor.run {
                self.appendLog(result.combinedOutput)
            }
        }
    }

    func exportModel() {
        runTask(title: dryRun ? "导出预检" : "开始导出") { [self] in
            let result = try await Shell.run(
                self.exportCommand,
                currentDirectory: self.repoPath,
                stream: self.appendLog
            )
            await MainActor.run {
                self.appendLog(result.combinedOutput)
            }
        }
    }

    func runRuntimeTool() {
        runTask(title: "运行 \(runtimeTool.title)") { [self] in
            let result = try await Shell.run(
                self.runtimeCommand,
                currentDirectory: self.repoPath,
                stream: self.appendLog
            )
            await MainActor.run {
                self.appendLog(result.combinedOutput)
            }
        }
    }

    func chooseOutputDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            outputDir = url.path
        }
    }

    func chooseRuntimeModel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            runtimeModelPath = url.path
        }
    }

    func chooseRuntimeImage() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            runtimeImagePath = url.path
        }
    }

    func chooseRepoDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            repoPath = url.path
            outputDir = url.appending(path: "exports").path
            checkDependencies()
            refreshModels()
        }
    }

    func applySelectedModelDefaults() {
        guard let model = selectedModel else { return }
        compression = model.compression ?? ""
        computePrecision = model.computePrecision ?? (exportType == .utility ? "float16" : "")
        maxContextLength = model.maxContextLength.map(String.init) ?? ""
        dynamicShapes = false
        utilityExtraArgs = ""
    }

    func appendLog(_ text: String) {
        guard !text.isEmpty else { return }
        if !logText.isEmpty, !logText.hasSuffix("\n") {
            logText.append("\n")
        }
        logText.append(text)
    }

    private func runTask(title: String, operation: @escaping () async throws -> Void) {
        guard !isRunning else { return }
        isRunning = true
        appendLog("\n$ \(title)")
        Task {
            do {
                try await operation()
            } catch {
                await MainActor.run {
                    appendLog("Error: \(error.localizedDescription)")
                }
            }
            await MainActor.run {
                isRunning = false
            }
        }
    }
}

struct ContentView: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        NavigationSplitView {
            VStack(alignment: .leading, spacing: 12) {
                DependencyPanel()
                Divider()
                ModelList()
            }
            .padding(14)
            .navigationSplitViewColumnWidth(min: 300, ideal: 340)
        } detail: {
            VStack(spacing: 0) {
                ExportPanel()
                Divider()
                RuntimePanel()
                Divider()
                LogPanel()
            }
        }
        .task {
            model.checkDependencies()
            model.refreshModels()
        }
    }
}

struct DependencyPanel: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("依赖检查", systemImage: "checklist")
                    .font(.headline)
                Spacer()
                Button {
                    model.checkDependencies()
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help("重新检查依赖")
            }

            ForEach(model.dependencies) { dependency in
                HStack(spacing: 8) {
                    Circle()
                        .fill(dependency.status.color)
                        .frame(width: 8, height: 8)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(dependency.name)
                            .lineLimit(1)
                        Text(dependency.status.title)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if dependency.status != .ok, dependency.installCommand != nil {
                        Button {
                            model.installDependency(dependency)
                        } label: {
                            Image(systemName: "square.and.arrow.down")
                        }
                        .buttonStyle(.borderless)
                        .help(dependency.installText ?? "安装")
                    }
                }
            }
        }
    }
}

struct ModelList: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("模型", systemImage: "shippingbox")
                    .font(.headline)
                Spacer()
                Button {
                    model.refreshModels()
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help("刷新模型列表")
            }

            Picker("类型", selection: $model.exportType) {
                ForEach(ExportType.allCases) { type in
                    Text(type.title).tag(type)
                }
            }
            .pickerStyle(.segmented)
            .onChange(of: model.exportType) {
                model.refreshModels()
            }

            if model.exportType != .diffusion {
                Picker("平台", selection: $model.platform) {
                    ForEach(TargetPlatform.allCases) { platform in
                        Text(platform.rawValue).tag(platform)
                    }
                }
                .pickerStyle(.segmented)
                .onChange(of: model.platform) {
                    model.refreshModels()
                }
            }

            List(selection: $model.selectedModelID) {
                ForEach(model.models) { entry in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(entry.displayTitle)
                            .font(.body)
                        Text(entry.hfId)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    .tag(entry.id)
                    .padding(.vertical, 3)
                }
            }
            .onChange(of: model.selectedModelID) {
                model.applySelectedModelDefaults()
            }
        }
    }
}

struct ExportPanel: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        Form {
            Section {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                    GridRow {
                        Text("仓库目录")
                        HStack {
                            TextField("", text: $model.repoPath)
                            Button {
                                model.chooseRepoDirectory()
                            } label: {
                                Image(systemName: "folder")
                            }
                            .help("选择 coreai-models 仓库目录")
                        }
                    }
                    GridRow {
                        Text("下载源")
                        Picker("", selection: $model.source) {
                            ForEach(ModelSource.allCases) { source in
                                Text(source.title).tag(source)
                            }
                        }
                        .pickerStyle(.segmented)
                    }
                    GridRow {
                        Text("输出目录")
                        HStack {
                            TextField("", text: $model.outputDir)
                            Button {
                                model.chooseOutputDirectory()
                            } label: {
                                Image(systemName: "folder")
                            }
                            .help("选择输出目录")
                        }
                    }
                    if model.exportType != .utility {
                        GridRow {
                            Text("压缩")
                            TextField("默认使用 registry 预设", text: $model.compression)
                        }
                    }
                    GridRow {
                        Text(model.exportType == .utility ? "dtype" : "精度")
                        TextField("默认使用 registry 预设", text: $model.computePrecision)
                    }
                    if model.exportType == .llm {
                        GridRow {
                            Text("上下文长度")
                            TextField("默认使用 registry 预设", text: $model.maxContextLength)
                        }
                    } else if model.exportType == .diffusion {
                        GridRow {
                            Text("组件")
                            TextField("空表示全部，例如: text_encoder unet", text: $model.components)
                        }
                    } else {
                        GridRow {
                            Text("脚本参数")
                            TextField("例如: --num-queries 64 --num-pts 1", text: $model.utilityExtraArgs)
                        }
                    }
                }
            }
            Section {
                Toggle("只使用本地缓存", isOn: $model.localFilesOnly)
                Toggle("覆盖已有导出", isOn: $model.overwrite)
                if model.exportType == .utility {
                    Toggle("动态 shape", isOn: $model.dynamicShapes)
                } else {
                    Toggle("只预检命令", isOn: $model.dryRun)
                }
            }
            Section {
                HStack {
                    Button {
                        model.checkOrDownloadModel()
                    } label: {
                        Label(model.localFilesOnly ? "检查模型" : "下载模型", systemImage: "arrow.down.circle")
                    }
                    .disabled(model.selectedModel == nil || model.isRunning)

                    Button {
                        model.exportModel()
                    } label: {
                        Label(
                            model.exportType != .utility && model.dryRun ? "预检导出" : "导出模型",
                            systemImage: "play.circle"
                        )
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.selectedModel == nil || model.isRunning)
                }
            }
            Section("命令") {
                Text(model.exportCommand.joined(separator: " "))
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .formStyle(.grouped)
        .padding(.top, 8)
    }
}

struct RuntimePanel: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        Form {
            Section("运行/验证") {
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                    GridRow {
                        Text("工具")
                        Picker("", selection: $model.runtimeTool) {
                            ForEach(RuntimeTool.allCases) { tool in
                                Text(tool.title).tag(tool)
                            }
                        }
                        .pickerStyle(.menu)
                    }
                    GridRow {
                        Text("模型路径")
                        HStack {
                            TextField("导出的 .aimodel 或 bundle 目录", text: $model.runtimeModelPath)
                            Button {
                                model.chooseRuntimeModel()
                            } label: {
                                Image(systemName: "folder")
                            }
                            .help("选择模型路径")
                        }
                    }
                    if model.runtimeTool == .llmRunner
                        || model.runtimeTool == .diffusionRunner
                        || model.runtimeTool == .imageSegmenter
                    {
                        GridRow {
                            Text("Prompt")
                            TextField("", text: $model.runtimePrompt)
                        }
                    }
                    if model.runtimeTool == .imageSegmenter || model.runtimeTool == .objectDetector {
                        GridRow {
                            Text("图片")
                            HStack {
                                TextField("", text: $model.runtimeImagePath)
                                Button {
                                    model.chooseRuntimeImage()
                                } label: {
                                    Image(systemName: "photo")
                                }
                                .help("选择图片")
                            }
                        }
                    }
                    if model.runtimeTool == .imageSegmenter {
                        GridRow {
                            Text("点")
                            TextField("100,100", text: $model.runtimePoint)
                        }
                    }
                }
                HStack {
                    Button {
                        model.runRuntimeTool()
                    } label: {
                        Label("运行验证", systemImage: "play")
                    }
                    .disabled(model.runtimeModelPath.isEmpty || model.isRunning)
                    Text(model.runtimeCommand.joined(separator: " "))
                        .font(.system(.caption, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                        .textSelection(.enabled)
                }
            }
        }
        .formStyle(.grouped)
        .frame(minHeight: 180)
    }
}

struct LogPanel: View {
    @EnvironmentObject private var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("日志", systemImage: "terminal")
                    .font(.headline)
                Spacer()
                Button {
                    model.logText = ""
                } label: {
                    Image(systemName: "trash")
                }
                .buttonStyle(.borderless)
                .help("清空日志")
            }
            ScrollView {
                Text(model.logText.isEmpty ? "等待操作" : model.logText)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
            }
            .background(Color(nsColor: .textBackgroundColor))
            .clipShape(RoundedRectangle(cornerRadius: 8))
        }
        .padding(14)
        .frame(minHeight: 220)
    }
}

struct ShellResult {
    let exitCode: Int32
    let stdout: String
    let stderr: String

    var combinedOutput: String {
        [stdout, stderr].filter { !$0.isEmpty }.joined(separator: "\n")
    }
}

enum Shell {
    static func run(
        _ arguments: [String],
        currentDirectory: String,
        stream: (@MainActor (String) -> Void)? = nil
    ) async throws -> ShellResult {
        try await Task.detached(priority: .userInitiated) {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            process.arguments = arguments
            process.currentDirectoryURL = URL(fileURLWithPath: currentDirectory, isDirectory: true)

            let outputPipe = Pipe()
            let errorPipe = Pipe()
            process.standardOutput = outputPipe
            process.standardError = errorPipe

            try process.run()
            let stdoutData = outputPipe.fileHandleForReading.readDataToEndOfFile()
            let stderrData = errorPipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()

            let stdout = String(data: stdoutData, encoding: .utf8) ?? ""
            let stderr = String(data: stderrData, encoding: .utf8) ?? ""
            if let stream {
                let combined = [stdout, stderr].filter { !$0.isEmpty }.joined(separator: "\n")
                if !combined.isEmpty {
                    await MainActor.run {
                        stream(combined)
                    }
                }
            }
            return ShellResult(exitCode: process.terminationStatus, stdout: stdout, stderr: stderr)
        }.value
    }
}

private func appendOption(_ name: String, _ value: String, to args: inout [String]) {
    let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
    if !trimmed.isEmpty {
        args.append(contentsOf: [name, trimmed])
    }
}

private func firstLine(_ text: String) -> String {
    text.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
}

private func findDefaultRepoPath() -> String {
    let fileManager = FileManager.default
    var candidates: [URL] = [
        URL(fileURLWithPath: fileManager.currentDirectoryPath, isDirectory: true),
        Bundle.main.bundleURL,
    ]
    if let executableURL = Bundle.main.executableURL {
        candidates.append(executableURL)
    }

    for candidate in candidates {
        var current = candidate.hasDirectoryPath ? candidate : candidate.deletingLastPathComponent()
        for _ in 0..<8 {
            let package = current.appending(path: "Package.swift").path
            let pythonPackage = current.appending(path: "python/pyproject.toml").path
            if fileManager.fileExists(atPath: package), fileManager.fileExists(atPath: pythonPackage) {
                return current.path
            }
            let parent = current.deletingLastPathComponent()
            if parent.path == current.path {
                break
            }
            current = parent
        }
    }

    return fileManager.currentDirectoryPath
}

private func splitCommandLine(_ text: String) -> [String] {
    var result: [String] = []
    var current = ""
    var quote: Character?
    var escaping = false

    for character in text {
        if escaping {
            current.append(character)
            escaping = false
            continue
        }
        if character == "\\" {
            escaping = true
            continue
        }
        if let activeQuote = quote {
            if character == activeQuote {
                quote = nil
            } else {
                current.append(character)
            }
            continue
        }
        if character == "\"" || character == "'" {
            quote = character
            continue
        }
        if character.isWhitespace {
            if !current.isEmpty {
                result.append(current)
                current = ""
            }
        } else {
            current.append(character)
        }
    }

    if !current.isEmpty {
        result.append(current)
    }
    return result
}
