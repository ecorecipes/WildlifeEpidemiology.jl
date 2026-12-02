# Typed domain exceptions for WildlifeEpidemiology.

"""
    EpidemiologyError <: Exception

Abstract root exception type for domain errors raised by `WildlifeEpidemiology`. Concrete
subtypes are [`ThermalDomainError`](@ref), [`TransmissionDomainError`](@ref), and
[`MissingEpidemiologyExtensionError`](@ref).
"""
abstract type EpidemiologyError <: Exception end

"""
    ThermalDomainError(message; parameter = :unknown)

Raised when a thermal performance curve (`BriereTPC`, `QuadraticTPC`, `GaussianTPC`,
`SharpeSchoolfieldTPC`) or thermal \$R_0(T)\$ specification violates physical or biological
domain constraints (such as `Tmax <= Tmin`, `Eh <= E`, nonpositive scale/width, or
temperatures below absolute zero).
"""
struct ThermalDomainError <: EpidemiologyError
    message::String
    parameter::Symbol
    function ThermalDomainError(message::AbstractString; parameter::Symbol = :unknown)
        return new(String(message), parameter)
    end
end

function Base.showerror(io::IO, e::ThermalDomainError)
    print(io, "ThermalDomainError: ", e.message)
    if e.parameter !== :unknown
        print(io, " (parameter: ", e.parameter, ")")
    end
    return nothing
end

"""
    TransmissionDomainError(message; parameter = :unknown)

Raised when a transmission matrix, next-generation splitting `(F, V)`, epidemic model, or
intervention violates epidemiological domain constraints (such as negative transmission
rates, singular or non-M-matrix removal operator `V`, nonpositive aggregation parameter
`k`, or invalid vaccination/biosecurity proportions).
"""
struct TransmissionDomainError <: EpidemiologyError
    message::String
    parameter::Symbol
    function TransmissionDomainError(message::AbstractString; parameter::Symbol = :unknown)
        return new(String(message), parameter)
    end
end

function Base.showerror(io::IO, e::TransmissionDomainError)
    print(io, "TransmissionDomainError: ", e.message)
    if e.parameter !== :unknown
        print(io, " (parameter: ", e.parameter, ")")
    end
    return nothing
end

"""
    MissingEpidemiologyExtensionError(operation::Symbol, package::Symbol)

Raised when an optional weak-dependency extension entry point (`operation`) is called before
its companion `package` (`DecisionAnalysis`, `EcologicalMonitoring`, `ResilienceCore`, or
`SciMLBase`) has been loaded via `using <package>`.
"""
struct MissingEpidemiologyExtensionError <: EpidemiologyError
    operation::Symbol
    package::Symbol
end

function Base.showerror(io::IO, e::MissingEpidemiologyExtensionError)
    print(
        io, "MissingEpidemiologyExtensionError: `", e.operation,
        "` requires the weak-dependency package `", e.package, "`; run `using ",
        e.package, "` first."
    )
    return nothing
end
