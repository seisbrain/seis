### Fixed

- `Patch.interpolate` and `Patch.resample` keep the units of a dimension of numbers, such as `distance` in metres. They were lost, so an integral along it came out without the metres and a later limit with units was refused.
- The label of a definite `Patch.integrate` along whole numbers or whole seconds is their mean, 1.5 for the channels 0 to 3, where it was cut to 1.
- `Patch.idft` gives the `data_type` back with the last dimension transformed, also where the dimensions were transformed one after another. Half the spectrum of complex samples is refused; its samples were wrong.
