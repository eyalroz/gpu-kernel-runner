#include "common_types.hpp"
#include "cmdline_arguments.hpp"
#include "execution_context.hpp"
#include "kernel_adapter.hpp"
#include "buffer_ops.hpp"

#include "nvrtc-related/build.hpp"
#include "nvrtc-related/execution.hpp"
#include "nvrtc-related/miscellany.hpp"
#include "opencl-related/build.hpp"
#include "opencl-related/execution.hpp"
#include "opencl-related/miscellany.hpp"

#include "util/miscellany.hpp"
#include "util/string.hpp"
#include "util/spdlog-extra.hpp"

#include <spdlog/spdlog.h>
#include <spdlog/cfg/env.h>

#include <iostream>
#include <vector>

using std::size_t;
using std::string;

void ensure_necessary_terms_were_defined(const execution_context_t& context)
{
    auto required_terms = util::transform_if<std::unordered_set<string>>(
        context.get_kernel_adapter().preprocessor_definition_details(),
        [](const auto& sad) { return sad.required; },
        [](const auto& sad) { return string{sad.name};});
    auto defined_valued_terms = util::keys(context.preprocessor_definitions.finalized.valued);
    auto all_defined_terms = util::union_(defined_valued_terms, context.preprocessor_definitions.finalized.valueless);
    auto required_but_undefined = util::difference(required_terms, all_defined_terms);
    if (not required_but_undefined.empty()) {
        die("Missing obligatory preprocessor definitions: {}", required_but_undefined);
    }
}

std::vector<filesystem::path> get_ecosystem_include_paths(execution_context_t& context)
{
    return (context.ecosystem == execution_ecosystem_t::cuda) ?
        get_ecosystem_include_paths_<execution_ecosystem_t::cuda>() :
        get_ecosystem_include_paths_<execution_ecosystem_t::opencl>();
}

void collect_include_paths(execution_context_t& context)
{
    // Note the relative order in which we place the includes; it is non-trivial.
    context.finalized_include_dir_paths = context.options.include_dir_paths;
    if (context.options.set_default_compilation_options) {
        auto source_file_include_dir = context.options.kernel.source_file.parent_path();
        if (source_file_include_dir.empty()) {
            // We can't rely on the dynamic compilation libraries accepting empty paths.
            // ... and note that "." is guaranteed to be portable to any platform
            source_file_include_dir = filesystem::path{"."};
        }
        context.finalized_include_dir_paths.insert(context.finalized_include_dir_paths.begin(), source_file_include_dir.string());

        auto ecosystem_include_paths = get_ecosystem_include_paths(context);
        util::append(ecosystem_include_paths, context.finalized_include_dir_paths);
    }

    for (const auto& path : context.finalized_include_dir_paths) {
        if (not filesystem::exists(path)) {
            spdlog::info("Include search path does not exist: {}", path.string());
        }
        else if (not filesystem::is_directory(path)) {
            spdlog::info("Include search path is not a directory: {}", path.string());
        }
    }
}

std::string resolve_input_buffer_filename(
    const execution_context_t&                      context,
    optional<string>                                buffer_cmdline_arg,
    const kernel_adapter::single_parameter_details& buffer_param_details)
{
    const auto& name = buffer_param_details.name;
    // Note: We're willing to accept user-requested filenames as-is; but if we're
    // performing a search, we'll only accept names for which the files actually exist
    if (buffer_cmdline_arg) {
        return buffer_cmdline_arg.value();
    }
    spdlog::debug("Input filename for buffer parameter '{}' not specified; will try its name and aliases as fallback filenames.", name);

    if (filesystem::exists(context.options.buffer_base_paths.input / name)) {
        return name;
    }
    else {
        spdlog::debug("Fallback input filename search for input buffer parameter '{}': No such file {}", name, (context.options.buffer_base_paths.input / name).string());
    }
    for(const auto& alias : buffer_param_details.get_aliases()) {
        filesystem::path input_file_for_alias = context.options.buffer_base_paths.input / alias;
        if (filesystem::exists(input_file_for_alias)) {
            return alias;
        }
        else {
            spdlog::debug("Fallback input filename search for input buffer parameter '{}': No such file {}", name, input_file_for_alias.string());
        }
    }
    die("Cannot locate an input buffer file for parameter {}", name);
}

std::string resolve_output_buffer_filename(
    execution_context_t&                     context,
    optional<string>                         buffer_cmdline_arg,
    kernel_adapter::single_parameter_details buffer_param_details)
{
    const auto& name = buffer_param_details.name;
    auto output_file =[&]() -> filesystem::path {
        if (is_input(buffer_param_details)) {
            // Note that, in this case, we ignore the command-line argument, since it has
            // already been taken into account via the input filename
            auto input_file = context.buffers.filenames.inputs[name].value();
            return input_file + ".out";
        }
        if (buffer_cmdline_arg) {
            return buffer_cmdline_arg.value();
        }
        auto default_filename = fmt::format("{}.out", name);
        return default_filename;
    }();

    // Note that if the output file gets created while the kernel runs, we might miss this fact
    // when trying to write to it.

    // TODO: Move this verification elsewhere? We could have a separate function called from main()
    // just for performing these checks
    if (filesystem::exists(output_file)) {
        if (not context.options.overwrite_allowed and not context.options.compile_only) {
            die("Writing the contents of output buffer '{}' would overwrite output buffer file: {}",
                name, output_file.string());
        }
        spdlog::info("Output buffer '{}' will overwrite {}", name, output_file.string());
    }
    return output_file.string();
}

void resolve_buffer_filenames(execution_context_t& context)
{
    // Note that, at this point, we assume all input buffer entries in the map
    // are resolved, i.e. engaged optionals.
    const auto& ka = *context.kernel_adapter_;

    const auto& args = context.kernel_arguments;
    auto params_with_args = util::keys(args);
    for(const auto& buffer : ka.all_buffer_details()) {
        if (buffer.name == nullptr or *(buffer.name) == '\0') {
            die("Empty/missing kernel parameter name encountered");
        }
        std::string buffer_name = buffer.name; // TODO: Yes, we should really switch to string_view's at some point...
        auto got_arg = util::contains(params_with_args, buffer.name);
        auto maybe_cmdline_name = value_if(got_arg, [&]() { return args.at(buffer.name); });
        if (is_input(buffer)) {
            context.buffers.filenames.inputs[buffer_name] = resolve_input_buffer_filename(context, maybe_cmdline_name, buffer);
            spdlog::debug("Input buffer file for parameter '{}': {}", buffer.name, context.buffers.filenames.inputs[buffer_name].value());
        }
        if (context.options.write_output_buffers_to_files and is_output(buffer)) {
            // Note: For an inout buffer, both name resolutions are called, and the
            // latter depends on the former having succeeded.
            context.buffers.filenames.outputs[buffer_name] = resolve_output_buffer_filename(context, maybe_cmdline_name, buffer);
            spdlog::debug("Output buffer file for parameter '{}': {}", buffer.name, context.buffers.filenames.outputs[buffer_name]);
        }
    }
}

// Note: We need the kernel adapter, and can't just be satisfied with the argument details,
// because the adapter might have overridden the parsing method with something more complex.
// If we eventually decide that's not a useful ability to have, we can avoid passing the
// adapter to this function.
void parse_scalars(execution_context_t &context)
{
    const auto& args = context.kernel_arguments;
    auto& adapter = context.get_kernel_adapter();
    auto all_scalar_details = adapter.scalar_parameter_details();
    for(const auto& spd : all_scalar_details) {
        if (not util::contains(args, spd.name)) continue; // Maybe we can generate this later
        // TODO: Consider not parsing anything at this stage, and just marshaling all the scalar arguments together.
        auto& arg_value = args.at(spd.name);
        spdlog::trace("Parsing command-line argument for scalar parameter '{}' from \"{}\"", spd.name, arg_value);
        context.scalar_input_arguments.raw[spd.name] = arg_value;
        context.scalar_input_arguments.typed[spd.name] =
            adapter.parse_cmdline_scalar_argument(spd, arg_value);
        spdlog::trace("Successfully parsed command-line argument for scalar parameter '{}'.", spd.name);
    }
}

void ensure_gpu_device_validity(
    execution_ecosystem_t  ecosystem,
    optional<unsigned>     platform_id,
    int                    device_id,
    bool                   need_ptx)
{
    spdlog::debug("Ensuring a GPU device with index {} exists{}",  device_id, (platform_id ? " on the specified platform" : ""));
    return (ecosystem == execution_ecosystem_t::opencl) ?
        ensure_gpu_device_validity_<execution_ecosystem_t::opencl>(platform_id, device_id, need_ptx) :
        ensure_gpu_device_validity_<execution_ecosystem_t::cuda>(platform_id, device_id, need_ptx);
}

void print_registered_kernel_keys() {
    auto const &scf = kernel_adapter::get_subclass_factory();
    auto kernel_names = util::keys(scf.instantiators());
    for (const auto &key : kernel_names) {
        std::cout << key << '\n';
    }
}

void list_opencl_platforms()
{
    auto platforms = [] {
        std::vector<cl::Platform> platforms_;
        cl::Platform::get(&platforms_);
        return platforms_;
    }();
    auto platform_id = 0;
    for(const auto& platform : platforms) {
        std::cout << "Platform " << platform_id << ": "
            << platform.getInfo<CL_PLATFORM_NAME>() << " (by "
            << platform.getInfo<CL_PLATFORM_VENDOR>() << ")\n";
        platform_id++;
    }
    std::cout << '\n';
}

void perform_early_exit_action(parsed_cmdline_options_t const& parsed)
{
    if (not early_exit_needed(parsed)) {
        throw std::invalid_argument("Parsed command-line options do not necessitate an early-exit action");
    }
    switch(parsed.early_exit_action.value()) {
        case early_exit_action_t::list_kernels:
            print_registered_kernel_keys(); break;
        case early_exit_action_t::list_opencl_platforms:
            list_opencl_platforms(); break;
        case early_exit_action_t::print_help:
        default:
            auto &ostream = parsed.valid ? std::cout : std::cerr;
            ostream << parsed.help_text.value() << '\n';
    }
}

void verify_key_validity(const std::string& key)
{
    if (not kernel_adapter::can_produce_subclass(string(key))) {
        die("No kernel adapter is registered for key {}", key);
    }
}

// TODO: Yes, make execution_context_t a proper class... and be less lax with the initialization
execution_context_t initialize_execution_context(const parsed_cmdline_options_t& parsed_options)
{
    // Somewhat redundant with later code
    ensure_gpu_device_validity(
        parsed_options.gpu_ecosystem,
        parsed_options.platform_id,
        parsed_options.gpu_device_id,
        parsed_options.write_ir_to_file);

    spdlog::debug("Initializing kernel execution context");

    execution_context_t execution_context {};
    execution_context.options = parsed_options;
    execution_context.ecosystem = parsed_options.gpu_ecosystem;
    execution_context.device_id = parsed_options.gpu_device_id;

    if (parsed_options.gpu_ecosystem == execution_ecosystem_t::cuda) {
        initialize_execution_context<execution_ecosystem_t::cuda>(execution_context);
    }
    else { // OpenCL
        initialize_execution_context<execution_ecosystem_t::opencl>(execution_context);
    }

    execution_context.kernel_adapter_ = kernel_adapter::produce_subclass(string(parsed_options.kernel.key));

    execution_context.buffers.image_names = image_names(*execution_context.kernel_adapter_);

    collect_include_paths(execution_context);
    execution_context.language_standard =
        parsed_options.language_standard ? parsed_options.language_standard :
        parsed_options.set_default_compilation_options ?
        execution_context.kernel_adapter_->default_language_standard(execution_context.ecosystem) :
        nullopt;

    return execution_context;
}

/**
 * Dealias a map whose keys may either be parameter names or aliases, into a map with only
 * proper parameter names for keys.
 *
 * @throws in case two aliases/names of the same parameter are in the map, i.e. if one
 * specified the same value twice for the same parameter, via an alias.
 */
template <typename Map>
Map dealias_map(const Map& map, const execution_context_t& context) noexcept(false) {
    auto param_details = context.kernel_adapter_->parameter_details();
    auto dealias_name = [&param_details](const string& alias) -> string {
        auto iter = std::find_if(std::cbegin(param_details), std::cend(param_details),
            [&](const kernel_adapter::single_parameter_details& spd) {
                bool result = spd.has_alias(alias);
                return result;
            } );
        return (iter == param_details.cend()) ? alias : iter->name;
    };

    return util::transform<Map>(map,
    [&dealias_name](const auto& pair) -> typename Map::value_type {
        const auto& param_name = pair.first;
        const auto& value = pair.second;
        return { dealias_name(param_name), value };
    } );
};

// The user may have specified arguments via aliases rather than their proper names
void dealias_arguments(execution_context_t &context)
{
    context.output_buffer_sizes = dealias_map(context.options.aliased_output_buffer_sizes, context);
    context.output_buffer_sizes = dealias_map(context.options.aliased_output_buffer_sizes, context);
    context.buffer_dimensions = dealias_map(context.options.aliased_buffer_dimensions, context);
    context.buffer_pitches = dealias_map(context.options.aliased_buffer_pitches, context);
    context.kernel_arguments = dealias_map(context.options.aliased_kernel_arguments, context);

    auto params_with_args = util::keys(context.kernel_arguments);
    spdlog::trace("Arguments have been specified on the command-line for parameters {}", params_with_args);
}

void finalize_kernel_function_name(execution_context_t& context)
{
    auto& kinfo = context.options.kernel;
    if (kinfo.function_name.empty()) {
        kinfo.function_name = context.kernel_adapter_->kernel_function_name();
        if (not util::is_valid_identifier(kinfo.function_name)) {
            die("The registered kernel function name for adapter '{}' is invalid: '{}'",
                kinfo.key, kinfo.function_name);
        }
    }

    if (context.options.write_ir_to_file and
        context.options.ptx_output_file.empty())
    {
        context.options.ptx_output_file =
        context.options.kernel.function_name + '.' +
        ptx_file_extension(context.options.gpu_ecosystem);
    }
}

bool build_kernel(execution_context_t& context)
{
    finalize_kernel_function_name(context);
    const auto& source_file = context.options.kernel.source_file;
    spdlog::debug("Reading the kernel from {}", source_file.string());
    auto kernel_source_buffer = util::read_file_as_null_terminated_string(source_file);
    auto kernel_source = static_cast<const char*>(kernel_source_buffer.data());
    bool build_succeeded;

    if (context.ecosystem == execution_ecosystem_t::cuda) {
        auto source_file_ = source_file.string();
        auto path_to_string = [](auto const& p) { return p.string(); };
        auto finalized_include_dir_path_strings = util::transform<std::vector<string>>(
            context.finalized_include_dir_paths,path_to_string);
        auto preinclude_file_strings = util::transform<std::vector<string>>(
            context.options.preinclude_files,path_to_string);
        auto result = build_cuda_kernel(
            *context.cuda.context,
            source_file_.c_str(),
            kernel_source,
            context.options.kernel.function_name.c_str(),
            context.options.set_default_compilation_options,
            context.options.generate_debug_info,
            context.options.generate_source_line_info,
            context.language_standard,
            finalized_include_dir_path_strings,
            preinclude_file_strings,
            context.preprocessor_definitions.finalized,
            context.options.extra_compilation_options);
        build_succeeded = result.succeeded;
        context.compilation_log = std::move(result.log);
        if (result.succeeded) {
            context.cuda.module = std::move(result.module);
            context.compiled_ir = std::move(result.ptx);
            context.cuda.kernel = std::move(result.kernel);
        }
        // Unfortunately, we sometimes get nuls at the end of the compiled-PTX string;
        // this should probably be fixed at the level of the cuda-api-wrappers library
        if (context.compiled_ir) { util::chomp_trailing_nuls(*context.compiled_ir); }
    }
    else {
        // Notes:
        // 1. We don't pass context.options.set_default_compilation_parameters,
        //    because at this point we've already applied this setting if necessary,
        //    so that this function will not issue compilation options not explicitly
        //    requested.
        // 2. Not using the language_standard option
        //
        auto result = build_opencl_kernel(
            context.opencl.context,
            context.opencl.device,
            context.device_id,
            context.options.kernel.function_name.c_str(),
            kernel_source,
            context.options.generate_debug_info,
            context.options.generate_source_line_info,
            context.options.write_ir_to_file,
            context.finalized_include_dir_paths,
            context.options.preinclude_files,
            context.preprocessor_definitions.finalized,
            context.options.extra_compilation_options);
        build_succeeded = result.succeeded;
        context.compilation_log = std::move(result.log);
        if (result.succeeded) {
            context.opencl.program = std::move(result.program);
            context.compiled_ir = std::move(result.ptx);
            context.opencl.built_kernel = std::move(result.kernel);
        }
    }
    if (build_succeeded) {
        spdlog::info("Kernel {} built successfully for GPU device {}.", context.options.kernel.key, context.device_id);
    }
    else {
        spdlog::error("Kernel {} build failed.", context.options.kernel.key);
    }
    // In some cases (perhaps even due to my own fault, the compilation log string
    // contains the trailing C-language string terminating null character '\0'. Let's clean
    // that up
    if (context.compilation_log and context.compilation_log->length() > 0 ) {
        if (context.compilation_log->back() == '\0') {
            context.compilation_log->pop_back();
        }
    }
    return build_succeeded;
}

void validate_scalars(execution_context_t& context)
{
    spdlog::debug("Validating scalar argument values");

    const auto& available_args = util::keys(context.scalar_input_arguments.typed);
    spdlog::trace("Available scalar arguments: {}", available_args);
    auto required_args = util::transform_if<std::vector<const char *>>(
        context.get_kernel_adapter().scalar_parameter_details(),
        [](const auto& sad) { return sad.required; },
        [](const auto& sad) { return sad.name; });

    spdlog::trace("Required scalar arguments: {}", required_args);

    for(const auto& required : required_args) {
        util::contains(available_args, required)
            or die("Required scalar argument {} not provided (and could not be deduced)", required);
    }
}

// Only call this if an argument has been specified and an input buffer has been read for the parameter
void validate_single_input_buffer_size(
    execution_context_t const& context,
    kernel_adapter::single_parameter_details buffer_details)
{
    auto name = buffer_details.name;
    auto const &buffer = context.buffers.host_side.inputs.at(name);
    auto calculated_size = resolve_buffer_size(buffer_details, context);
    if (not calculated_size) {
        spdlog::debug("No size calculator nor specified size for input buffer '{}'; assuming size is valid", buffer_details.name);
        return;
    }
    if (*calculated_size == buffer.size()) {
        spdlog::trace("Input buffer '{}' is of size {} bytes, as expected", name, buffer.size());
        return;
    }
    // TODO: Should we really accept oversized _image_ inputs?
    if (context.options.accept_oversized_inputs and *calculated_size < buffer.size()) {
        spdlog::info("Input buffer '{}' is of size {} bytes, exceeding the expected size of {} bytes",
            buffer_details.name, buffer.size(), *calculated_size);
        return;
    }
    die("Input buffer for kernel argument '{}' is of size {} bytes, {} its required {}size of {} bytes",
        buffer_details.name, buffer.size(),
        (buffer.size() > calculated_size ? "exceeding" : "lower than"),
        (context.options.accept_oversized_inputs ? "minimum " : ""),
        *calculated_size);
}

void validate_input_buffer_sizes(execution_context_t& context)
{
    spdlog::debug("Validating input buffer sizes");
    auto& all_params = context.kernel_adapter_->parameter_details();
    auto input_buffer_details = util::filter(all_params,
        [&](const auto& param_details) { return is_input(param_details) and is_buffer(param_details); });
    for (auto const& buffer_details : input_buffer_details) {
        validate_single_input_buffer_size(context, buffer_details);
    }
}


void validate_arguments(execution_context_t& context)
{
    validate_scalars(context);
    validate_input_buffer_sizes(context); // this includes images

    if (not context.kernel_adapter_->extra_validity_checks(context)) {
        // TODO: Have the kernel adapter report an error instead of just a boolean;
        // but we don't want it to know about spdlog, so it should probably
        // return a runtime_error (?)
        die("The combination of input arguments (scalars and buffers) and preprocessor definitions is invalid.");
    }
    spdlog::info("Kernel arguments are fully valid (scalars and input buffers, including any inout)");
}

void generate_additional_scalar_arguments(execution_context_t& context)
{
    auto& adapter = context.get_kernel_adapter();
    auto generated_scalars = adapter.generate_additional_scalar_arguments(context);
    if (not generated_scalars.empty()) {
        spdlog::debug("Generated additional scalar arguments: {}", util::keys(generated_scalars));
    }
    context.scalar_input_arguments.typed.insert(generated_scalars.begin(), generated_scalars.end());
    auto all_scalar_details = adapter.scalar_parameter_details();
}

void schedule_single_run(execution_context_t& context, run_index_t run_index)
{
    if (spdlog::level_is_at_least(spdlog::level::debug)) {
        spdlog::debug("Preparing for kernel run {1:>{0}} of {2:>{0}} (1-based).",
            util::naive_num_digits(context.options.num_runs),
            run_index + 1, context.options.num_runs);
    }
    if (context.options.zero_output_buffers) {
        schedule_zero_output_buffers(context);
    }
    if (context.options.clear_l2_cache) {
        schedule_zero_single_raw_buffer(context, context.buffers.device_side.l2_cache_clearing_gadget.value());
        spdlog::debug("Hopefully cleared the L2 cache by memset'ing a dummy buffer");
    }
    schedule_reset_of_inout_buffers_working_copy(context);

    if (context.ecosystem == execution_ecosystem_t::cuda) {
        launch_and_time_cuda_kernel(context, run_index);
    }
    else {
        launch_and_time_opencl_kernel(context, run_index);
    }
    spdlog::debug("{0} {2:>{1}} on GPU {3} done",
        context.options.sync_after_kernel_execution ? "Scheduling of kernel run" : "Kernel run",
        util::naive_num_digits(context.options.num_runs), run_index+1, context.device_id);
}

void finalize_kernel_arguments(execution_context_t& context)
{
    spdlog::debug("Marshaling kernel arguments.");
    context.finalized_arguments = context.kernel_adapter_->marshal_kernel_arguments(context);
    if (context.ecosystem == execution_ecosystem_t::opencl) {
        set_opencl_kernel_arguments(context.opencl.built_kernel, context.finalized_arguments);
    }
    else {
        auto num_args = context.finalized_arguments.pointers.size();
        auto num_digits = util::naive_num_digits(num_args);
        for(size_t i = 0; i < context.finalized_arguments.pointers.size() - 1; i++ ) {
            auto arg = context.finalized_arguments.pointers[i];
            auto spd = context.kernel_adapter_->parameter_details()[i];
            if (is_scalar(spd)) {
                spdlog::trace("Kernel argument {0:1}: Scalar", i, num_digits);
                continue;
            }
            auto as_double_ptr = static_cast<const void* const *>(arg);
            void const* buffer_ptr = *as_double_ptr;
            spdlog::trace("Kernel argument {}: Buffer at {}", i, buffer_ptr);
        }
    }
    spdlog::debug("Finalized {} arguments for kernel function \"{}\"",
        context.finalized_arguments.pointers.size() - 1,
        context.options.kernel.function_name);
}

void prepare_kernel_launch_config(execution_context_t& context)
{
    spdlog::debug("Creating a launch configuration.");
    auto lc_components = context.kernel_adapter_->make_launch_config(context);
    has_zeros(lc_components) and die(
        "The kernel adapter provided invalid launch configuration components, containing zero-dimensions: "
        "{}{}{}",
        has_zeros(lc_components.block_dimensions) ? "block dimensions  " : "",
        has_zeros(lc_components.grid_dimensions) ? "grid dimensions  " : "",
        has_zeros(lc_components.overall_grid_dimensions) ? "overall grid dimensions" : "");
    lc_components.deduce_missing();
    context.kernel_launch_configuration = realize_launch_config(lc_components, context.ecosystem);

    auto gd = lc_components.grid_dimensions.value();
    auto bd = lc_components.block_dimensions.value();
    auto ogd = lc_components.overall_grid_dimensions.value();

    spdlog::info("Launch configuration: Block dimensions:   {:>11} x {:>5} x {:>5} = {:15} threads", bd[0], bd[1], bd[2], bd[0] * bd[1] * bd[2]);
    spdlog::info("Launch configuration: Grid dimensions:    {:>11} x {:>5} x {:>5} = {:15} blocks ", gd[0], gd[1], gd[2], gd[0] * gd[1] * gd[2]);
    spdlog::info("                                          ----------------------------------------------------");
    spdlog::info("Launch configuration: Overall dimensions: {:>11} x {:>5} x {:>5} = {:15} threads", ogd[0], ogd[1], ogd[2], ogd[0] * ogd[1] * ogd[2]);
    if (context.ecosystem == execution_ecosystem_t::cuda) {
        spdlog::info("Launch configuration: Dynamic shared memory:  {} bytes", lc_components.dynamic_shared_memory_size.value_or(0));
    }
    spdlog::debug("Overall dimensions cover full blocks? {}", lc_components.full_blocks());
}

void maybe_print_compilation_log(bool compilation_succeeded, execution_context_t& context)
{
    bool empty_log = context.compilation_log and
                     std::all_of(context.compilation_log.value().cbegin(),context.compilation_log.value().cend(),isspace);

    if (not compilation_succeeded) {
        if (not context.compilation_log ) {
            spdlog::error("No compilation log produced.");
        }
        else if (empty_log) {
            spdlog::error("Compilation log is empty.");
        }
        else {
            spdlog::error("Kernel compilation log:\n{}\n", context.compilation_log.value());
        }
        return;
    }
    if (not context.options.always_print_compilation_log) { return; }
    if (not context.compilation_log) {
        spdlog::error("No compilation log produced.");
        return;
    }
    if (empty_log) {
        spdlog::debug("Compilation log is empty.");
    }
    spdlog::info("Printing kernel compilation log.");
    std::cout << context.compilation_log.value()
              << util::newline_if_missing(context.compilation_log.value());
}

void handle_compilation_log(bool compilation_succeeded, execution_context_t& context)
{
    maybe_print_compilation_log(compilation_succeeded, context);
    if (context.compilation_log and not context.options.compilation_log_file.empty()) {
        auto log { context.compilation_log.value() };
        write_data_to_file(
            "compilation log for", context.options.kernel.key,
            // TODO: Get rid of this, use a proper span and const span...
            as_region(log),
            context.options.compilation_log_file,
            context.options.overwrite_allowed,
            log_file_write_at_info_level);
    }
}

void maybe_write_intermediate_representation(execution_context_t& context)
{
    if (not context.options.write_ir_to_file) { return; }
    const auto& ptx = context.compiled_ir.value();
    write_data_to_file(
        "generated PTX for kernel", context.options.kernel.key,
        as_region(ptx),
        context.options.ptx_output_file,
        context.options.overwrite_allowed,
        log_file_write_at_info_level);
}

void print_execution_durations(std::ostream& os, const durations_t& execution_durations)
{
    for (const auto &duration: execution_durations) {
        os << duration.count() << '\n';
    }
    os << std::flush;
}

void handle_execution_durations(execution_context_t &context)
{
    if (not context.options.time_with_events) { return; }
    context.durations = (context.ecosystem == execution_ecosystem_t::cuda) ?
        compute_durations(context.cuda.timing_events):
        compute_durations(context.opencl.timing_events);

    if (context.options.print_execution_durations) {
        print_execution_durations(std::cout, context.durations);
    }
    if (not context.options.execution_durations_file.empty()) {
        std::ofstream ofs(context.options.execution_durations_file.string());
        print_execution_durations(ofs, context.durations);
    }
}

void apply_preprocessor_definition_defaults(execution_context_t& context)
{
    auto ppds_with_defaults = util::filter(
        context.get_kernel_adapter().preprocessor_definition_details(),
        [](const auto& spd) { return spd.default_value != nullptr;});
    for(auto const& ppd : ppds_with_defaults) {
        if (not util::contains(context.options.preprocessor_definitions.valued, ppd.name)) {
            context.preprocessor_definitions.generated.valued.emplace(ppd.name, ppd.default_value);
        }
    }
}

void generate_additional_preprocessor_defines(execution_context_t& context)
{
    spdlog::debug("Generating additional preprocessor definitions");
    context.kernel_adapter_->generate_additional_preprocessor_definitions(context);
    const auto& generated = context.preprocessor_definitions.generated;
    auto nothing_generated = (generated.valued.empty() and generated.valueless.empty());
    {
        auto log_level = nothing_generated ? spdlog::level::debug : spdlog::level::info;
        spdlog::log(log_level, "Generated {} value-less and {} valued preprocessor definitions",
                    generated.valueless.size(), generated.valued.size());
    }
    for(const auto& valued_def : generated.valued) {
        spdlog::debug("Generated preprocessor definition: {}={}", valued_def.first, valued_def.second);
    }
    for(const auto& valueless_def : generated.valueless) {
        spdlog::debug("Generated preprocessor definition: {}", valueless_def);
    }
}

void finalize_preprocessor_definitions(execution_context_t& context)
{
    context.preprocessor_definitions.finalized.valueless =
        util::union_(
            context.options.preprocessor_definitions.valueless,
            context.preprocessor_definitions.generated.valueless);
    context.preprocessor_definitions.finalized.valued =
        util::incremental_map_union(
            context.options.preprocessor_definitions.valued,
            context.preprocessor_definitions.generated.valued);
}

void complete_execution(const execution_context_t& context)
{
    if (not context.options.sync_after_kernel_execution) {
        if (context.ecosystem == execution_ecosystem_t::cuda) {
            context.cuda.stream->synchronize();
        }
        else {
            context.opencl.queue.finish();
        }
    }
}

void verify_launch_configuration(execution_context_t const& context)
{
    switch(context.ecosystem) {
    case execution_ecosystem_t::opencl:
        validate_launch_configuration_<execution_ecosystem_t::opencl>(context);
        break;
    case execution_ecosystem_t::cuda:
    default:
        validate_launch_configuration_<execution_ecosystem_t::cuda>(context);
    }
}

void initialize_logging()
{
    spdlog::set_level(spdlog::level::info);
    spdlog::cfg::load_env_levels(); // support setting the logging verbosity with an environment variable
}

// Make sure that, for every one of the image kernel parameters, the command-line
// has specified sufficient information about the relevant argument fo for us to derive the rest and launch the
// kernel
void ensure_image_arguments_are_well_described(execution_context_t const& context)
{
    for (auto const& image_name : image_names(*context.kernel_adapter_)) {
        auto dims = util::safe_lookup(context.buffer_dimensions, image_name);
        dims or die("No dimensions specified for kernel image parameter {}", image_name);
        auto image_dimensionality = dims->size();
        auto pitches = util::safe_lookup(context.buffer_pitches, image_name);
        if (pitches and pitches->size() != image_dimensionality) {
            die ("For kernel image parameter {} with {} dimensions, expected {} pitches but got {}",
                image_name, dims->size(), image_dimensionality, pitches->size());
        };
    }
}

int main(int argc, char** argv)
{
    initialize_logging();
    auto parsed_cmdline_options = parse_command_line(argc, argv);

    if (parsed_cmdline_options.early_exit_action) {
        perform_early_exit_action(parsed_cmdline_options);
        exit (parsed_cmdline_options.valid ? EXIT_SUCCESS : EXIT_FAILURE);
    }

    execution_context_t context = initialize_execution_context(parsed_cmdline_options);

    if (not context.options.compile_only) {
        dealias_arguments(context);
        parse_scalars(context);
        resolve_buffer_filenames(context);
    }

    apply_preprocessor_definition_defaults(context);
    generate_additional_preprocessor_defines(context);
    finalize_preprocessor_definitions(context);
    ensure_necessary_terms_were_defined(context);
    auto build_succeeded = build_kernel(context);
    handle_compilation_log(build_succeeded, context);
    build_succeeded or die();

    maybe_write_intermediate_representation(context);

    if (context.options.compile_only) { return EXIT_SUCCESS; }

    ensure_image_arguments_are_well_described(context);
    read_input_buffers_from_files(context);
    generate_additional_scalar_arguments(context);
    validate_arguments(context);
    create_host_side_output_buffers(context);
    create_all_device_side_buffers(context);
    copy_input_buffers_to_device(context);

    finalize_kernel_arguments(context);
    prepare_kernel_launch_config(context);
    verify_launch_configuration(context);

    for(run_index_t ri = 0; ri < context.options.num_runs; ri++) {
        schedule_single_run(context, ri);
    }
    complete_execution(context);
    handle_execution_durations(context);
    if (context.options.write_output_buffers_to_files) {
        copy_outputs_from_device(context);
        write_buffers_to_files(context);
    }

    spdlog::info("All done.");
}

