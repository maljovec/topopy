# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [Unreleased] [0.0.5] - 2018 - 03 - 26
### Added
- TODO

### Changed
- TODO
- `MorseComplex`, `MorseSmaleComplex`, `MergeTree` and `ContourTree` compute
  in double precision instead of single, and persistence reaches Python at
  full precision instead of 6 significant digits. Persistence values change in
  their last digits, and values that were only tied in single precision are no
  longer tied, which can change the result where ties mattered.
- `MorseComplex` and `MorseSmaleComplex` build their merge hierarchy with a
  union-find sweep instead of a merge queue. Without tied values the hierarchy
  is unchanged, except that a persistence can differ in its last digit, now
  that it is one subtraction rather than a running sum. With tied values,
  ties are now broken by index throughout, which can change persistences,
  saddles and parents.

### Removed
- TODO

## [0.0.4] - 2018 - 03 - 05
### Added
- TODO

### Changed
- TODO

### Removed
- TODO

## [0.0.3] - 2018 - 02 - 09
### Added
- TODO

## [0.0.2] - 2018 - 02 -09
### Changed
- TODO

## [0.0.1] - 2018 - 01 -26
### Added
- TODO

### Changed
- TODO

## [0.0.0] - YYYY - MM -DD
### Changed
- TODO

### Fixed
- TODO


[Unreleased]: https://github.com/olivierlacan/keep-a-changelog/compare/v0.0.4...HEAD
[0.0.4]: https://github.com/olivierlacan/keep-a-changelog/compare/v0.0.3...v0.0.4
[0.0.3]: https://github.com/olivierlacan/keep-a-changelog/compare/v0.0.2...v0.0.3
[0.0.2]: https://github.com/olivierlacan/keep-a-changelog/compare/v0.0.1...v0.0.2
[0.0.1]: https://github.com/olivierlacan/keep-a-changelog/compare/v0.0.0...v0.0.1
