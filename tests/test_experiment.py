from __future__ import annotations

import unittest
from unicodedata import normalize

import numpy as np
import xarray as xr

from pyathina.experiment import (
    BACKUP_METADATA_KEY,
    COPY_METADATA_KEY,
    STACKED_IMAGE_SOURCES_METADATA_KEY,
    STACKED_IMAGES_METADATA_KEY,
    Experiment,
    ExperimentFolder,
    ExperimentItem,
)
from pyathina.models import ImageStack


class ExperimentTests(unittest.TestCase):
    def test_notebook_titles_use_numeric_suffixes(self) -> None:
        experiment = Experiment()

        first = experiment.add_notebook("Analysis")
        second = experiment.add_notebook("Analysis")
        third = experiment.add_notebook("Analysis")

        self.assertEqual(first.title, "Analysis")
        self.assertEqual(second.title, "Analysis_1")
        self.assertEqual(third.title, "Analysis_2")

    @staticmethod
    def _stack(name: str, value: float = 0.0) -> ImageStack:
        return ImageStack(
            np.full((2, 3, 4), value, dtype=np.float32),
            name=name,
        )

    def test_keeps_multiple_stacks_and_disambiguates_names(self) -> None:
        experiment = Experiment()
        first = experiment.add_stack(self._stack("scan.dat", 1.0))
        second = experiment.add_stack(self._stack("scan.dat", 2.0))

        self.assertEqual(len(experiment), 2)
        self.assertEqual(first.name, "scan.dat")
        self.assertEqual(second.name, "scan.dat_0")
        self.assertEqual(second.stack.name, "scan.dat_0")
        np.testing.assert_array_equal(
            experiment.get(second.item_id).stack.data,
            np.full((2, 3, 4), 2.0, dtype=np.float32),
        )

    def test_adds_data_to_current_folder_and_disambiguates_there(self) -> None:
        experiment = Experiment()
        folder = experiment.create_folder("Analysis")
        experiment.set_current_folder(folder.folder_id)

        first = experiment.add_stack(self._stack("scan"))
        second = experiment.add_stack(self._stack("scan"))
        root_copy = experiment.add_stack(
            self._stack("scan"),
            parent_id=experiment.root_folder_id,
        )

        self.assertEqual(first.parent_id, folder.folder_id)
        self.assertEqual(second.name, "scan_0")
        self.assertEqual(root_copy.name, "scan")
        self.assertEqual(
            experiment.item_path(first.item_id),
            "root/Analysis/scan",
        )
        self.assertEqual(
            experiment.item_path(root_copy.item_id),
            "root/scan",
        )

    def test_folder_names_are_unique_within_parent(self) -> None:
        experiment = Experiment()
        experiment.create_folder("Analysis")

        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.create_folder("analysis")

    def test_names_with_accents_stored_apart(self) -> None:
        # å as an a and a ring, from a file's name on a Mac: "prov_å" could
        # be there twice, and none who typed the name found it.
        apart = normalize("NFD", "prov_å")
        experiment = Experiment()
        first = experiment.add_stack(self._stack(apart))
        second = experiment.add_stack(self._stack("prov_å"))
        self.assertEqual((first.name, second.name), ("prov_å", "prov_å_0"))
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.rename_item(second.item_id, apart)
        experiment.create_folder(apart)
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.create_folder("prov_å")
        titles = [experiment.add_notebook(title).title for title in (apart, "prov_å")]
        self.assertEqual(titles, ["prov_å", "prov_å_1"])
        # As an experiment of an earlier athina holds them.
        item = ExperimentItem("1", apart, self._stack(apart), self._stack(apart))
        opened = Experiment.from_records([ExperimentFolder("2", apart)], [item])
        self.assertEqual(opened.get("1").name, "prov_å")
        self.assertEqual(opened.get_folder("2").name, "prov_å")

    def test_renames_folder_and_dataset_with_unique_names(self) -> None:
        experiment = Experiment()
        folder = experiment.create_folder("Analysis")
        sibling = experiment.create_folder("Other")
        item = experiment.add_stack(
            self._stack("raw"),
            parent_id=folder.folder_id,
        )
        duplicate = experiment.add_stack(
            self._stack("taken"),
            parent_id=folder.folder_id,
        )

        experiment.rename_folder(folder.folder_id, "Results")
        experiment.rename_item(item.item_id, "renamed")

        self.assertEqual(folder.name, "Results")
        self.assertEqual(item.name, "renamed")
        self.assertEqual(item.stack.name, "renamed")
        self.assertEqual(item.original_stack.name, "renamed")
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.rename_folder(sibling.folder_id, "results")
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.rename_item(item.item_id, duplicate.name.upper())
        with self.assertRaisesRegex(ValueError, "cannot be renamed"):
            experiment.rename_folder(experiment.root_folder_id, "New root")

    def test_imported_stack_is_owned_copy(self) -> None:
        experiment = Experiment()
        source = self._stack("source", 1.0)

        item = experiment.add_stack(source)
        source.data[:] = 9.0

        np.testing.assert_array_equal(
            item.stack.data,
            np.full((2, 3, 4), 1.0, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            item.original_stack.data,
            np.full((2, 3, 4), 1.0, dtype=np.float32),
        )

    def test_a_list_shows_the_folder_of_datasets_with_one_name(self) -> None:
        # Two scans, each with its cp: a list of both could not tell them
        # apart (2026-12-22).
        experiment = Experiment()
        sample = experiment.create_folder("sample")
        scan1 = experiment.create_folder("scan1", parent_id=sample.folder_id)
        scan2 = experiment.create_folder("scan2")
        root = experiment.root_folder_id
        items = [
            experiment.add_stack(self._stack(name), name=name, parent_id=parent)
            for name, parent in (
                ("cp", scan1.folder_id), ("cm", scan1.folder_id), ("cp", scan2.folder_id), ("cp", root),
            )
        ]
        self.assertEqual(
            experiment.list_names(items), ["cp [sample/scan1]", "cm", "cp [scan2]", "cp [root]"]
        )
        # Once in the list: the name alone. So is one dataset listed twice.
        self.assertEqual(experiment.list_names(items[:2]), ["cp", "cm"])
        self.assertEqual(experiment.list_names([items[0], items[0]]), ["cp", "cp"])
        # A list that says more than the name, and an entry without a dataset.
        self.assertEqual(
            experiment.list_names([items[0], items[2], None], ["fit of cp", "fit of cp", "fit of cp"]),
            ["fit of cp [sample/scan1]", "fit of cp [scan2]", "fit of cp"],
        )

    def test_move_item_to_folder_and_disambiguate_name(self) -> None:
        experiment = Experiment()
        target = experiment.create_folder("Target")
        existing = experiment.add_stack(
            self._stack("scan"),
            parent_id=target.folder_id,
        )
        moved = experiment.add_stack(self._stack("scan"))

        experiment.move_item(moved.item_id, target.folder_id)

        self.assertEqual(existing.name, "scan")
        self.assertEqual(moved.parent_id, target.folder_id)
        self.assertEqual(moved.name, "scan_0")
        self.assertEqual(moved.stack.name, "scan_0")

    def test_processing_update_preserves_original_stack(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(self._stack("raw", 1.0))
        processed = self._stack("raw [aligned]", 3.0)

        experiment.update_stack(item.item_id, processed)

        np.testing.assert_array_equal(item.stack.data, processed.data)
        np.testing.assert_array_equal(
            item.original_stack.data,
            np.full((2, 3, 4), 1.0, dtype=np.float32),
        )

    def test_backup_restores_only_exact_paired_source(self) -> None:
        experiment = Experiment()
        source = experiment.add_stack(self._stack("raw", 1.0))

        backup = experiment.create_backup(source.item_id)

        self.assertEqual(backup.name, "raw_undo")
        self.assertEqual(backup.kind, "backup")
        self.assertEqual(
            backup.stack.data_array.attrs[BACKUP_METADATA_KEY][
                "source_item_id"
            ],
            source.item_id,
        )
        self.assertIs(experiment.backup_for(source.item_id), backup)
        self.assertIs(experiment.source_for_backup(backup.item_id), source)
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.create_backup(source.item_id)

        backup.name = "raw_undo_0"
        backup.stack.name = backup.name
        self.assertIsNone(experiment.backup_for(source.item_id))
        with self.assertRaisesRegex(ValueError, "exact-name"):
            experiment.restore_from_backup(source.item_id)
        backup.name = "raw_undo"
        backup.stack.name = backup.name

        source.stack.data[:] = 9.0
        source.kind = "processed"
        restored, used_backup = experiment.restore_from_backup(source.item_id)

        self.assertIs(used_backup, backup)
        self.assertIsNone(experiment.get(backup.item_id))
        self.assertIsNone(experiment.backup_for(source.item_id))
        self.assertEqual(restored.kind, "loaded")
        np.testing.assert_array_equal(restored.stack.data, 1.0)
        self.assertNotIn(
            BACKUP_METADATA_KEY,
            restored.stack.data_array.attrs,
        )
        restored.stack.data[:] = 7.0
        np.testing.assert_array_equal(backup.stack.data, 1.0)

    def test_restore_gives_back_the_whole_dataset_as_it_was(self) -> None:
        # Made 4D since its backup, a stack got it back in one chunk only,
        # and the backup was deleted.
        stack = ImageStack(np.arange(24.0).reshape(2, 3, 4), name="img")
        chunks = ImageStack(np.arange(48.0).reshape(2, 2, 3, 4), name="img")
        for before, since in ((stack, chunks), (chunks, stack)):
            with self.subTest(before=before.data.shape):
                experiment = Experiment()
                item = experiment.add_stack(before)
                experiment.create_backup(item.item_id)
                experiment.update_stack(item.item_id, since.owned_copy(), whole=True)
                self.assertEqual(item.full_stack.data.shape, since.data.shape)
                experiment.restore_from_backup(item.item_id)
                np.testing.assert_array_equal(item.full_stack.data, before.data)
                np.testing.assert_array_equal(item.original_stack.data, before.data)
                self.assertEqual(len(experiment.items()), 1)

    def test_backup_reuses_one_preserved_pixel_buffer(self) -> None:
        experiment = Experiment()
        source = experiment.add_stack(self._stack("raw", 1.0))

        backup = experiment.create_backup(source.item_id)

        self.assertIs(backup.stack, backup.original_stack)
        self.assertTrue(
            np.shares_memory(
                source.original_stack.data,
                backup.stack.data,
            )
        )
        self.assertFalse(
            np.shares_memory(source.stack.data, backup.stack.data)
        )
        source.stack.data[:] = 9.0
        np.testing.assert_array_equal(backup.stack.data, 1.0)

    def test_a_backup_is_renamed_only_with_its_dataset_and_the_pair_stays(self) -> None:
        experiment = Experiment()
        folder = experiment.create_folder("Other")
        source = experiment.add_stack(self._stack("raw"))
        backup = experiment.create_backup(source.item_id)

        experiment.rename_item(source.item_id, "new name")
        self.assertEqual((source.name, backup.name), ("new name", "new name_undo"))
        self.assertEqual({backup.full_stack.name, backup.original_stack.name}, {"new name_undo"})
        self.assertIs(experiment.backup_for(source.item_id), backup)
        self.assertIs(experiment.source_for_backup(backup.item_id), source)
        # Neither changes when one of the two names is taken.
        experiment.add_stack(self._stack("Taken_undo"))
        with self.assertRaisesRegex(ValueError, "'taken_undo' .the name its backup would get. already exists"):
            experiment.rename_item(source.item_id, "taken")
        self.assertEqual((source.name, backup.name), ("new name", "new name_undo"))
        with self.assertRaisesRegex(ValueError, "cannot be renamed"):
            experiment.rename_item(backup.item_id, "other backup")
        with self.assertRaisesRegex(ValueError, "before moving"):
            experiment.move_item(source.item_id, folder.folder_id)
        with self.assertRaisesRegex(ValueError, "cannot be moved"):
            experiment.move_item(backup.item_id, folder.folder_id)

    def test_make_copy_uses_numbered_names_and_independent_data(self) -> None:
        experiment = Experiment()
        source = experiment.add_stack(self._stack("raw", 2.0))

        first = experiment.make_copy(source.item_id)
        second = experiment.make_copy(source.item_id)

        self.assertEqual(first.name, "raw_0")
        self.assertEqual(second.name, "raw_1")
        self.assertEqual(first.kind, "copy")
        source.stack.data[:] = 8.0
        np.testing.assert_array_equal(first.stack.data, 2.0)
        first.stack.data[:] = 4.0
        np.testing.assert_array_equal(second.stack.data, 2.0)

    def test_make_copy_supports_profiles(self) -> None:
        experiment = Experiment()
        source_profile = xr.DataArray(
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            dims=("distance",),
            coords={
                "distance": xr.DataArray(
                    [0.0, 1.0, 2.0],
                    dims=("distance",),
                    attrs={"units": "eV"},
                )
            },
            attrs={
                "pyathina_analysis": {
                    "analysis_type": "xps_profile",
                    "result": {"x_label": "Kinetic Energy (eV)"},
                }
            },
        )
        source = experiment.add_profile(
            source_profile,
            name="xps",
            kind="xps profile",
        )

        copied = experiment.make_copy(source.item_id)

        self.assertEqual(copied.name, "xps_0")
        self.assertEqual(copied.kind, "copy")
        self.assertIsNone(copied.stack)
        self.assertIsNotNone(copied.profile)
        np.testing.assert_array_equal(copied.profile.values, [1.0, 2.0, 3.0])
        self.assertEqual(
            copied.profile.attrs[COPY_METADATA_KEY]["source_item_id"],
            source.item_id,
        )
        assert source.profile is not None
        source.profile.values[:] = 9.0
        np.testing.assert_array_equal(copied.profile.values, [1.0, 2.0, 3.0])

    def test_stack_items_preserves_order_and_flattens_provenance(self) -> None:
        experiment = Experiment()
        folder = experiment.create_folder("Analysis")
        experiment.set_current_folder(folder.folder_id)
        first = experiment.add_stack(self._stack("first", 1.0))
        prior_stack = self._stack("prior", 2.0)
        prior_stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY] = [
            "second",
            ["third"],
        ]
        prior = experiment.add_stack(prior_stack)

        stacked = experiment.stack_items([prior.item_id, first.item_id])
        duplicate = experiment.stack_items([first.item_id, prior.item_id])

        self.assertEqual(stacked.name, "ath_stack")
        self.assertEqual(duplicate.name, "ath_stack_0")
        self.assertEqual(stacked.kind, "stack")
        self.assertEqual(stacked.parent_id, folder.folder_id)
        np.testing.assert_array_equal(stacked.stack.data[:2], 2.0)
        np.testing.assert_array_equal(stacked.stack.data[2:], 1.0)
        self.assertEqual(
            stacked.stack.data_array.attrs[STACKED_IMAGES_METADATA_KEY],
            ["second", "third", "first[0]", "first[1]"],
        )
        self.assertEqual(
            len(
                stacked.stack.data_array.attrs[
                    STACKED_IMAGE_SOURCES_METADATA_KEY
                ]
            ),
            stacked.stack.n_images,
        )
        self.assertEqual(
            stacked.stack.data_array.attrs["ListOfOperations"],
            ["stack_items"],
        )

    def test_a_stack_of_maps_of_numbers_holds_numbers(self) -> None:
        # Of domains, say: turned or moved, it takes the nearest pixels as each
        # of its maps does, not the 1 of a negative domain between 0 and 2.
        from pyathina.image_operations import is_numbered_map, rotate_stack

        experiment = Experiment()
        values = np.zeros((1, 12, 12))
        values[:, 3:9, 3:9] = 2.0
        ids = {}
        for name, record in (("one", True), ("two", True), ("counts", False)):
            stack = ImageStack(values.copy(), name=name)
            if record:
                stack.data_array.attrs["DomainSegmentation"] = {"mode": "signed"}
            ids[name] = experiment.add_stack(stack).item_id
        joined = experiment.stack_items([ids["one"], ids["two"]])
        self.assertTrue(is_numbered_map(joined.stack))
        turned = rotate_stack(joined.stack, 13.0).data
        self.assertEqual(np.unique(turned[np.isfinite(turned)]).tolist(), [0.0, 2.0])
        again = experiment.stack_items([joined.item_id, ids["one"]])
        self.assertTrue(is_numbered_map(again.stack))
        self.assertFalse(is_numbered_map(experiment.stack_items([ids["one"], ids["counts"]]).stack))

    def test_stacking_single_images_numbers_the_layers(self) -> None:
        experiment = Experiment()
        first = experiment.add_stack(ImageStack(np.zeros((1, 4, 4)), name="a"))
        second = experiment.add_stack(ImageStack(np.ones((1, 4, 4)), name="b"))
        stacked = experiment.stack_items([first.item_id, second.item_id])
        z = stacked.stack.data_array.coords["z"]
        np.testing.assert_array_equal(z.values, [0.0, 1.0])
        self.assertEqual(z.attrs.get("units"), "index")

    def test_stacking_keeps_physical_z_values(self) -> None:
        experiment = Experiment()
        items = []
        for energy in (700.0, 705.0):
            stack = ImageStack(np.zeros((1, 4, 4)), name=f"e{energy:g}")
            stack.data_array = stack.data_array.assign_coords(
                z=("z", [energy], {"long_name": "energy", "units": "eV"})
            )
            items.append(experiment.add_stack(stack))
        stacked = experiment.stack_items([item.item_id for item in items])
        np.testing.assert_array_equal(
            stacked.stack.data_array.coords["z"].values, [700.0, 705.0]
        )

    def test_modified_time_is_saved_and_loaded(self) -> None:
        import tempfile
        from pathlib import Path

        from pyathina.project_io import load_experiment_hdf5, save_experiment_hdf5

        experiment = Experiment()
        item = experiment.add_stack(ImageStack(np.zeros((1, 4, 4)), name="a"))
        self.assertEqual(item.last_modified_utc, item.added_utc)
        experiment.touch(item.item_id)
        self.assertTrue(item.modified_utc)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "e.h5"
            save_experiment_hdf5(experiment, path)
            loaded = load_experiment_hdf5(path).get(item.item_id)
        self.assertEqual(loaded.modified_utc, item.modified_utc)
        self.assertEqual(loaded.added_utc, item.added_utc)
        self.assertEqual(experiment.snapshot().get(item.item_id).modified_utc, item.modified_utc)

    def test_backup_dataset_can_be_included_in_stack(self) -> None:
        experiment = Experiment()
        source = experiment.add_stack(self._stack("raw", 1.0))
        backup = experiment.create_backup(source.item_id)
        other = experiment.add_stack(self._stack("other", 2.0))

        stacked = experiment.stack_items(
            [backup.item_id, other.item_id]
        )

        self.assertEqual(stacked.stack.n_images, 4)
        np.testing.assert_array_equal(stacked.stack.data[:2], 1.0)

    def test_stack_items_rejects_different_lateral_dimensions(self) -> None:
        experiment = Experiment()
        first = experiment.add_stack(self._stack("first"))
        second = experiment.add_stack(
            ImageStack(np.zeros((1, 4, 4)), name="second")
        )

        with self.assertRaisesRegex(
            ValueError,
            "same lateral dimensions",
        ):
            experiment.stack_items([first.item_id, second.item_id])

        self.assertEqual(len(experiment), 2)

    def test_remove_returns_item(self) -> None:
        experiment = Experiment()
        item = experiment.add_stack(self._stack("remove me"))

        removed = experiment.remove(item.item_id)

        self.assertIs(removed, item)
        self.assertEqual(len(experiment), 0)

    def test_move_folder_preserves_nested_contents_and_current_folder(
        self,
    ) -> None:
        experiment = Experiment()
        source = experiment.create_folder("Source")
        child = experiment.create_folder(
            "Child",
            parent_id=source.folder_id,
        )
        target = experiment.create_folder("Target")
        experiment.set_current_folder(child.folder_id)
        nested = experiment.add_stack(self._stack("nested"))

        moved = experiment.move_folder(source.folder_id, target.folder_id)

        self.assertIs(moved, source)
        self.assertEqual(source.parent_id, target.folder_id)
        self.assertEqual(child.parent_id, source.folder_id)
        self.assertEqual(nested.parent_id, child.folder_id)
        self.assertEqual(
            experiment.folder_path(child.folder_id),
            "root/Target/Source/Child",
        )
        self.assertEqual(experiment.current_folder_id, child.folder_id)

    def test_move_folder_rejects_cycles_root_and_duplicate_names(self) -> None:
        experiment = Experiment()
        source = experiment.create_folder("Source")
        child = experiment.create_folder(
            "Child",
            parent_id=source.folder_id,
        )
        target = experiment.create_folder("Target")
        experiment.create_folder("Source", parent_id=target.folder_id)

        with self.assertRaisesRegex(ValueError, "root"):
            experiment.move_folder(
                experiment.root_folder_id,
                target.folder_id,
            )
        with self.assertRaisesRegex(ValueError, "itself"):
            experiment.move_folder(source.folder_id, source.folder_id)
        with self.assertRaisesRegex(ValueError, "descendants"):
            experiment.move_folder(source.folder_id, child.folder_id)
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiment.move_folder(source.folder_id, target.folder_id)

    def test_remove_folder_removes_nested_datasets_and_resets_current(self) -> None:
        experiment = Experiment()
        parent = experiment.create_folder("Parent")
        child = experiment.create_folder("Child", parent_id=parent.folder_id)
        experiment.set_current_folder(child.folder_id)
        nested = experiment.add_stack(self._stack("nested"))

        removed_folders, removed_items = experiment.remove_folder(parent.folder_id)

        self.assertEqual({folder.name for folder in removed_folders}, {"Parent", "Child"})
        self.assertEqual([item.item_id for item in removed_items], [nested.item_id])
        self.assertEqual(experiment.current_folder_id, experiment.root_folder_id)
        self.assertIsNone(experiment.get(nested.item_id))

    def test_change_signature_never_matches_a_freed_object(self) -> None:
        experiment = Experiment()
        item = experiment.add_profile(
            xr.DataArray(np.arange(3.0), dims=("x",)), name="p", kind="line profile"
        )
        signature = item.change_signature()
        self.assertEqual(item.change_signature(), signature)
        for _ in range(3):  # each replacement frees the previous profile
            item.profile = item.profile.copy(deep=True)
            self.assertNotEqual(item.change_signature(), signature)
        experiment.update_modified_times()
        item.profile.attrs["note"] = "same dict, changed in place"
        self.assertEqual(experiment.update_modified_times(), [])
        item.profile.attrs = {"note": "a new dict"}
        self.assertEqual(experiment.update_modified_times(), [item.item_id])
        # Replaced and stamped at once (as update_stack does): still reported.
        item.profile = item.profile.copy(deep=True)
        experiment.touch(item.item_id)
        self.assertEqual(experiment.update_modified_times(), [item.item_id])
        self.assertEqual(experiment.update_modified_times(), [])
        # Changed in place and stamped (a drawing, a note): not replaced.
        item.profile.attrs["note"] = "in place"
        experiment.touch(item.item_id)
        self.assertEqual(experiment.update_modified_times(), [])


if __name__ == "__main__":
    unittest.main()
