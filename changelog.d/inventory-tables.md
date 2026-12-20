### Changed

- `seis.Inventory` is seis's own class, no longer a subclass of ObsPy's, and needs no ObsPy: an immutable selection of a StationXML file with the tables `stations` and `channels`, `select`, `get_coordinates`, `get_response` and `write`. `Inventory.from_table` makes one from a DataFrame, `Inventory.from_obspy` and `to_obspy` convert. `seis.read_inventory(path, format=None)` takes one file: no URL, no pattern of names, no `level`. Programs and `remove_response` take ObsPy's inventories as before.
- `Inventory.get_response` gives a `seis.inventory.Response` with `sensitivity`, `input_units`, `output_units`, the table `stages` and `spectrum(frequencies, output="VEL")`, which replaces `seis.inventory.response_spectrum`. It refuses the output of a ground motion for inputs that are none, where `response_spectrum` gave the response as it is for `"VEL"`. `evalresp_frequencies` is gone: `numpy.fft.rfftfreq`.
- `remove_response` and `remove_sensitivity` take, at a time where one epoch of a channel ends and the next starts, the one that starts, as every other function does ([#102](https://github.com/seisbrain/seis/issues/102)).
- `remove_response` applies polynomials of any order to the samples over the gains of the later stages. Before, as ObsPy does, it took them for straight lines and went by the overall sensitivity.
- Reading StationXML checks what seis keeps of it only: an operator without an agency or an e-mail address that is none does not stop it.
- A response without stages and one with an incomplete decimation say what is missing, with the channel.
- `sio.write_stations` to StationXML takes none of ObsPy's options (`level`, `validate`, `nsmap`): write `inventory.to_obspy()` with ObsPy for these.
