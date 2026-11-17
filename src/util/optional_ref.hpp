/**
 * @file
 *
 * @brief An implementation of a optional-reference class (as optional<T&> is 
 * problematic semantically and not supported in C++14 nor C++17), supported 
 * by our choices regarding optional's
 *
 */
#ifndef GPU_KERNEL_RUNNER_OPTIONAL_REF_HPP_
#define GPU_KERNEL_RUNNER_OPTIONAL_REF_HPP_

#include "optional_and_any.hpp"

/**
 * A non-owning reference type which also has a disengaged state, i.e.
 * the non-owning equivalent of a @ref optional .
 *
 * @tparam T the reference type, without the reference itself. This means
 * that if T is const, it's the equivalent of a `const&`. The const-ness of
 * an optional_ref value itself only regards whether one can set it to refer
 * to a different value.
 */
template<typename T>
struct optional_ref {
	using value_type = T;
	optional_ref() noexcept: ptr_(nullptr) { }
	optional_ref(T& v) noexcept : ptr_(&v) { }
	optional_ref(optional_ref const& other) = default;
	optional_ref(optional_ref&& other) noexcept : ptr_(other.ptr_) { }

	template<typename> friend struct optional_ref;

	template<typename U, typename = typename std::enable_if<std::is_convertible<U*, T*>::value>::type>
	optional_ref(optional_ref<U> const& other) noexcept : ptr_(other.ptr_) { }

	optional_ref(nullopt_t) noexcept : ptr_(nullptr) { }

	template<typename U, typename = typename std::enable_if<std::is_convertible<U*, T*>::value>::type>
	optional_ref(optional<U> const& other) noexcept : ptr_(other ? &*other : nullptr) { }

	// Unlike regular references, this type cannot extend the life of the value held by an rvalue optional; so we
	// offer no constructor of the form: optional_ref(optional<U> && other)

	~optional_ref() noexcept = default;
	bool has_value() const noexcept	{ return ptr_ != nullptr; }
	void reset() noexcept { ptr_ = nullptr; }
	void rebind(T& v) noexcept { ptr_ = &v; }
	T& value() const { return *ptr_; }
	T& value_or(T& fallback_ref) const noexcept	{ return has_value() ? value() : fallback_ref; }

	optional_ref& operator=(optional_ref const & other) = default;
	optional_ref& operator=(optional_ref&& other) = default;
	optional_ref& operator=(T const& value) = delete;
	optional_ref& operator=(T&& value) = delete;

	T& operator*() noexcept { return *ptr_; }
	const T& operator*() const noexcept { return *ptr_; }
	T* operator->() noexcept { return ptr_; }
	T const* operator->() const noexcept { return ptr_; }
	explicit operator bool() const noexcept { return has_value(); }

protected:
	T* ptr_;
};

#endif //GPU_KERNEL_RUNNER_OPTIONAL_REF_HPP_

